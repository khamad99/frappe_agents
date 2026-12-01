# Copyright (c) 2026, Malik AlZubaidi and contributors
# For license information, please see LICENSE

"""A hint after an unknown field name.

A model that guesses a fieldname gets "Unknown field" and often guesses again,
or gives up. The read tools now add the nearest real fieldnames, or say why a
child-table field cannot be used, after the same text. The hint is built from
the fields the running user may read: a field above their permlevel, masked
for them, or marked sensitive in Agent Settings is never named, because a name
alone tells the user that the field exists.
"""

import frappe

from frappe_agents.tests.fixtures import (
	DRAFT_USER,
	OPEN_USER,
	ORDER_DT,
	RESTRICTED_USER,
	TICKET_DT,
	VENDOR_DT,
	AgentTestCase,
	call_tool,
	make_matrix_agent,
	rule,
)

ADMIN = "Administrator"


class TestFieldHints(AgentTestCase):
	def setUp(self) -> None:
		super().setUp()
		frappe.cache.delete_keys("masked_fields::")
		doctypes = ("ToDo", "Contact", TICKET_DT, ORDER_DT, VENDOR_DT)
		self.agent = make_matrix_agent(
			[rule(doctype, can_read=1) for doctype in doctypes], autonomy="Suggest"
		)

	def error(self, user: str, tool: str, args: dict) -> str:
		payload, _run = call_tool(user, tool, args, agent=self.agent.name)
		self.assertFalse(payload["ok"], payload.get("result"))
		return payload["error"]

	def search_error(self, user: str, doctype: str, **args) -> str:
		return self.error(user, "search_documents", {"doctype": doctype, **args})

	def test_a_near_name_is_suggested(self):
		error = self.search_error(ADMIN, "ToDo", filters={"descripton": "x"})

		self.assertIn("Unknown filter field descripton on ToDo.", error)
		self.assertIn("Did you mean description", error)

	def test_a_label_names_its_field(self):
		error = self.search_error(ADMIN, "Contact", fields=["email_address"])

		self.assertIn("Unknown field email_address on Contact.", error)
		self.assertIn("Did you mean email_id (Email Address)?", error)

	def test_a_child_field_says_it_is_a_child_table(self):
		error = self.search_error(ADMIN, "Contact", filters={"email_ids.email_id": "a@example.com"})

		self.assertIn("Unknown filter field email_ids.email_id on Contact.", error)
		self.assertIn("email_ids is a child table (Contact Email).", error)
		self.assertIn("This tool cannot filter or select a child-table field.", error)
		self.assertIn("Its rows have email_id.", error)

	def test_status_word_points_to_docstatus(self):
		error = self.search_error(ADMIN, "ToDo", fields=["name", "status_word"])

		self.assertIn("Unknown field status_word on ToDo.", error)
		self.assertIn("status_word is in every result row. It is not a field: filter on docstatus.", error)

	def test_a_field_the_user_cannot_read_is_never_named(self):
		"""secret_note and the order rows' unit_cost are at permlevel 1."""
		self.assertIn(
			"Did you mean secret_note", self.search_error(OPEN_USER, TICKET_DT, filters={"secret_not": 1})
		)
		self.assertNotIn(
			"secret_note", self.search_error(RESTRICTED_USER, TICKET_DT, filters={"secret_not": 1})
		)

		child = {"filters": {"items.unit_cost": 1}}
		self.assertIn("Its rows have unit_cost.", self.search_error(OPEN_USER, ORDER_DT, **child))
		error = self.search_error(RESTRICTED_USER, ORDER_DT, **child)
		self.assertIn("items is a child table", error)
		self.assertNotIn("Its rows have", error)

	def test_a_masked_field_is_never_named(self):
		"""iban is an Agent Sensitive Field row on the order and its rows, and masked on the vendor."""
		self.assertNotIn("iban", hint(self.search_error(OPEN_USER, ORDER_DT, filters={"iban_no": "x"})))
		self.assertNotIn("Its rows have", self.search_error(OPEN_USER, ORDER_DT, filters={"items.iban": "x"}))
		self.assertNotIn("iban", hint(self.search_error(DRAFT_USER, VENDOR_DT, filters={"iban_no": "x"})))
		# A near name of a field nobody hides does get a hint.
		self.assertIn("Did you mean amount", self.search_error(OPEN_USER, ORDER_DT, filters={"amount_no": 1}))

	def test_no_close_name_keeps_the_bare_text(self):
		error = self.search_error(ADMIN, "ToDo", filters={"zqxw": 1})

		self.assertEqual(error, "Unknown filter field zqxw on ToDo.")

	def test_order_by_and_aggregate_give_the_hint(self):
		error = self.search_error(ADMIN, "ToDo", order_by="descripton asc")
		self.assertIn("Cannot order by descripton on ToDo.", error)
		self.assertIn("Did you mean description", error)

		error = self.error(ADMIN, "aggregate_documents", {"doctype": "ToDo", "group_by": ["statuss"]})
		self.assertIn("Unknown field statuss on ToDo.", error)
		self.assertIn("Did you mean status", error)

		error = self.error(
			ADMIN, "aggregate_documents", {"doctype": "ToDo", "metrics": [{"fn": "max", "field": "modifed"}]}
		)
		self.assertIn("Did you mean modified", error)


def hint(error: str) -> str:
	"""The text after the tool's own first sentence."""
	return error.split(". ", 1)[1] if ". " in error else ""
