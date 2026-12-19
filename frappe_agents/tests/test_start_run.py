# Copyright (c) 2026, Malik AlZubaidi and contributors
# For license information, please see LICENSE

"""The chat entry point.

`start_run` never executes anything: it decides whether this user may talk to
this agent, then queues a run stamped with the identity it must execute under.
The queue itself is patched out — this is about what gets written, not about RQ.
"""

from unittest.mock import patch

import frappe

from frappe_agents.api import list_agents, start_run
from frappe_agents.tests.fixtures import (
	AGENT,
	OPEN_USER,
	PERMLEVEL_ROLE,
	PROFILE,
	RESTRICTED_USER,
	AgentTestCase,
	as_user,
)


class TestStartRun(AgentTestCase):
	def make_agent(self, label: str, **values) -> str:
		agent = frappe.get_doc(
			{
				"doctype": "Agent",
				"agent_name": f"FA {label} {frappe.generate_hash(length=6)}",
				"enabled": 1,
				"run_as": "Session User",
				"model_profile": PROFILE,
				"autonomy": "Suggest",
				"max_steps": 3,
				**values,
			}
		)
		agent.flags.ignore_permissions = True
		agent.insert(ignore_permissions=True)
		return agent.name

	def test_queues_a_run_owned_by_the_session_user(self):
		with as_user(RESTRICTED_USER), patch("frappe.enqueue") as enqueue:
			result = start_run(agent=AGENT, message="How many tickets are open?")

		enqueue.assert_called_once()
		self.assertEqual(enqueue.call_args.kwargs["run_name"], result["run"])

		values = frappe.db.get_value(
			"Agent Run",
			result["run"],
			["status", "effective_user", "owner", "run_as_mode", "conversation", "input_message"],
			as_dict=True,
		)
		self.assertEqual(values.status, "Queued")
		self.assertEqual(values.effective_user, RESTRICTED_USER)
		self.assertEqual(values.owner, RESTRICTED_USER)
		self.assertEqual(values.run_as_mode, "Session User")
		self.assertEqual(values.conversation, result["conversation"])
		self.assertEqual(values.input_message, "How many tickets are open?")

		conversation = frappe.db.get_value(
			"Agent Conversation", result["conversation"], ["user", "owner", "agent"], as_dict=True
		)
		self.assertEqual(conversation.user, RESTRICTED_USER)
		self.assertEqual(conversation.owner, RESTRICTED_USER)
		self.assertEqual(conversation.agent, AGENT)

	def test_service_user_agents_cannot_be_started_from_chat(self):
		name = self.make_agent("Service Agent", run_as="Service User", service_user=OPEN_USER)

		with as_user(RESTRICTED_USER), patch("frappe.enqueue") as enqueue:
			with self.assertRaises(frappe.ValidationError):
				start_run(agent=name, message="Run as someone else, please")
			enqueue.assert_not_called()

	def test_agent_is_gated_on_its_allowed_roles(self):
		name = self.make_agent("Gated Agent", allowed_roles=[{"role": PERMLEVEL_ROLE}])

		with as_user(RESTRICTED_USER), patch("frappe.enqueue") as enqueue:
			with self.assertRaises(frappe.PermissionError):
				start_run(agent=name, message="Let me in")
			enqueue.assert_not_called()

		with as_user(OPEN_USER), patch("frappe.enqueue"):
			result = start_run(agent=name, message="I hold the role")
		self.assertTrue(result["run"])

	def test_list_agents_hides_agents_the_user_may_not_use(self):
		name = self.make_agent("Gated Agent", allowed_roles=[{"role": PERMLEVEL_ROLE}])

		with as_user(RESTRICTED_USER):
			visible = {row["name"] for row in list_agents()}
		self.assertIn(AGENT, visible)
		self.assertNotIn(name, visible)

		with as_user(OPEN_USER):
			visible = {row["name"] for row in list_agents()}
		self.assertIn(name, visible)

	def test_empty_message_is_refused(self):
		with as_user(RESTRICTED_USER), patch("frappe.enqueue") as enqueue:
			with self.assertRaises(frappe.ValidationError):
				start_run(agent=AGENT, message="   ")
			enqueue.assert_not_called()

	def spend(self, budget: int, tokens_in: int, tokens_out: int, read: int = 0, written: int = 0) -> str:
		"""An agent with this budget and one finished run today that spent these tokens."""
		name = self.make_agent("Budget Agent", daily_token_budget=budget)
		frappe.get_doc(
			{
				"doctype": "Agent Run",
				"agent": name,
				"effective_user": RESTRICTED_USER,
				"run_as_mode": "Session User",
				"surface": "Desk Chat",
				"status": "Completed",
				"input_message": "How many tickets are open?",
				"tokens_in": tokens_in,
				"tokens_out": tokens_out,
				"cache_read_tokens": read,
				"cache_write_tokens": written,
			}
		).insert(ignore_permissions=True)
		return name

	def assert_refused(self, name: str, used: int) -> None:
		with as_user(RESTRICTED_USER), patch("frappe.enqueue") as enqueue:
			with self.assertRaises(frappe.ValidationError) as caught:
				start_run(agent=name, message="One more, please")
			enqueue.assert_not_called()
		self.assertIn(f"{used} of {used}", str(caught.exception))

	def assert_starts_with_budget(self, name: str, budget: int) -> None:
		frappe.db.set_value("Agent", name, "daily_token_budget", budget)
		frappe.clear_document_cache("Agent", name)
		with as_user(RESTRICTED_USER), patch("frappe.enqueue"):
			self.assertTrue(start_run(agent=name, message="One more, please")["run"])

	def test_the_daily_budget_weighs_cache_reads_and_writes(self):
		"""A token read from the cache counts 0.1, one written to it 1.25, every other
		token 1. 32,100 in with 30,000 read and 2,000 written, and 50 out:
		32,100 - 27,000 + 500 + 50 = 5,650. A cold run writes the prompt to the cache,
		so it counts above its raw tokens: 31,687 + 7,920 + 777 = 40,384, not 32,464."""
		for budget, spent in (
			(5650, {"tokens_in": 32100, "tokens_out": 50, "read": 30000, "written": 2000}),
			(40384, {"tokens_in": 31687, "tokens_out": 777, "written": 31680}),
		):
			with self.subTest(budget=budget):
				name = self.spend(budget, **spent)

				self.assert_refused(name, budget)
				self.assert_starts_with_budget(name, budget + 1)

	def test_a_run_with_no_cache_counts_as_before(self):
		"""A provider with no cache reports 0 in both columns: in + out, as before."""
		name = self.spend(32150, tokens_in=32100, tokens_out=50)

		self.assert_refused(name, 32150)
		self.assert_starts_with_budget(name, 32151)
