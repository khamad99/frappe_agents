# Copyright (c) 2026, Malik AlZubaidi and contributors
# For license information, please see LICENSE

"""The read tools hold back masked and sensitive fields.

Two sources say a field is held back. Frappe masks a field for a user who lacks
the `mask` right at its permlevel, so that user's search shows "<restricted>"
and a user with the right gets the value, as in the Desk. Agent Settings →
Sensitive Fields holds for every user, also one who reads the field in the Desk:
the value never reaches the model, whoever asks.

A held-back field is never filtered, ordered, totalled or grouped on either: a
filter that matches is as good as the value.

The cast is local to this module. `FA Test Payee` has a sensitive phone in its
list view, a sensitive balance, a masked mobile number and a plain email.
`PAYEE_READER` reads it with no `mask` right. `PAYEE_UNMASKER` reads it and holds
the `mask` right.

The same holds where a held-back value turns up by another way: a report column,
the doctype's field list, and a comment or an email that quotes the value. Each
result names the fields the agent settings hold back, so the model can say who
held the value back.
"""

import json
from unittest.mock import patch

import frappe
from frappe.core.doctype.report.report import Report

from frappe_agents.context.slices import MASKED, RESTRICTED, get_slice
from frappe_agents.tests.fixtures import (
	IBAN_FIELD,
	OPEN_USER,
	ORDER_DT,
	ORDER_ITEM_DT,
	ORDER_LIVE,
	ORDER_RATE,
	RESTRICTED_USER,
	AgentTestCase,
	_append_fields,
	_make_child_doctype,
	_make_doctype,
	_make_user,
	as_user,
	call_tool,
	make_comment,
	make_matrix_agent,
	rule,
)
from frappe_agents.tools.aggregate_tools import TOOLS as AGGREGATE_TOOLS
from frappe_agents.tools.context_tools import TOOLS as CONTEXT_TOOLS
from frappe_agents.tools.read_tools import TOOLS as READ_TOOLS
from frappe_agents.tools.registry import sync_tools

PAYEE_DT = "FA Test Payee"
ACCOUNT_DT = "FA Test Payee Account"
BATCH_DT = "FA Test Payee Batch"
SPLIT_DT = "FA Test Payee Split"
READER_ROLE = "FA Test Payee Reader"
UNMASKER_ROLE = "FA Test Payee Unmasker"
PAYEE_READER = "fa-payee-reader@example.com"
PAYEE_UNMASKER = "fa-payee-unmasker@example.com"

PAYEE = "FA Payee Leak Probe"
PHONE = "+971500001234"
MOBILE = "+971509999999"
EMAIL = "probe@example.com"
SENSITIVE = ("phone", "balance")
ACCOUNT = "FA Account Probe"
HOLDER = "FA Holder Probe"
BATCH = "FA Batch Probe"
REPORT = "FA Test Payee Register"


class SensitiveFieldsTestCase(AgentTestCase):
	def setUp(self) -> None:
		super().setUp()
		# Both doctypes first: creating one commits whatever this test wrote before it.
		_ensure_payee_doctype()
		_ensure_account_doctype()
		_ensure_batch_doctypes()
		_mark_sensitive(self)
		frappe.get_doc(
			{
				"doctype": PAYEE_DT,
				"payee_name": PAYEE,
				"phone": PHONE,
				"mobile_no": MOBILE,
				"email_id": EMAIL,
				"balance": 500,
			}
		).insert(ignore_permissions=True)
		self.agent = make_matrix_agent([rule(PAYEE_DT, can_read=1)], autonomy="Suggest")

	def call(self, user: str, tool: str, args: dict) -> dict:
		payload, _ = call_tool(user, tool, dict(args, doctype=PAYEE_DT), self.agent.name)
		return payload

	def search(self, user: str, **args) -> dict:
		payload = self.call(user, "search_documents", args)
		self.assertTrue(payload["ok"], payload["error"])
		return payload["result"]

	def refused(self, user: str, tool: str, args: dict) -> str:
		payload = self.call(user, tool, args)
		self.assertFalse(payload["ok"], payload.get("result"))
		return payload["error"]


class TestSearch(SensitiveFieldsTestCase):
	def test_search_shows_restricted_for_a_sensitive_field(self):
		result = self.search(PAYEE_READER, fields=["name", "phone"])

		self.assertEqual(result["rows"][0]["phone"], RESTRICTED)
		self.assertEqual(result["restricted_fields"], ["phone"])

		# phone is in the list view, so the default columns ask for it too.
		default = self.search(PAYEE_READER)
		self.assertEqual(default["rows"][0]["phone"], RESTRICTED)
		self.assertIn("phone", default["restricted_fields"])

	def test_search_names_the_fields_the_agent_settings_hold_back(self):
		result = self.search(PAYEE_READER, fields=["name", "phone", "mobile_no", "email_id"])

		self.assertEqual(result["rows"][0]["phone"], RESTRICTED)
		self.assertEqual(result["rows"][0]["mobile_no"], RESTRICTED)
		self.assertEqual(result["restricted_fields"], ["phone", "mobile_no"])
		# mobile_no is masked for this user: the user's permissions hold it back.
		self.assertEqual(result["held_back_by_agent_settings"], ["phone"])

	def test_search_shows_restricted_for_a_masked_field(self):
		result = self.search(PAYEE_READER, fields=["name", "mobile_no"])

		self.assertEqual(result["rows"][0]["mobile_no"], RESTRICTED)
		self.assertEqual(result["restricted_fields"], ["mobile_no"])

	def test_a_user_with_the_mask_right_sees_the_value(self):
		"""Frappe does not mask the field for this user, so neither does the agent."""
		result = self.search(PAYEE_UNMASKER, fields=["name", "mobile_no"], filters={"mobile_no": MOBILE})

		self.assertEqual(result["rows"][0]["mobile_no"], MOBILE)
		self.assertEqual(result["restricted_fields"], [])

		payload = self.call(PAYEE_UNMASKER, "get_document_slice", {"name": PAYEE, "slice": "fields"})
		self.assertTrue(payload["ok"], payload["error"])
		self.assertEqual(payload["result"]["fields"]["mobile_no"], MOBILE)

	def test_a_sensitive_field_is_restricted_for_a_user_who_reads_it(self):
		"""Sensitive Fields hold for every user, also one who reads the field in the Desk."""
		result = self.search(PAYEE_UNMASKER, fields=["name", "phone"])
		self.assertEqual(result["rows"][0]["phone"], RESTRICTED)

		payload = self.call(PAYEE_UNMASKER, "get_document_slice", {"name": PAYEE, "slice": "fields"})
		self.assertTrue(payload["ok"], payload["error"])
		self.assertEqual(payload["result"]["fields"]["phone"], RESTRICTED)

	def test_search_refuses_a_filter_on_a_masked_or_sensitive_field(self):
		like = ["like", "+97150%"]
		for fieldname, value in (
			("phone", PHONE),
			("phone", like),
			("mobile_no", MOBILE),
			("mobile_no", like),
		):
			with self.subTest(fieldname=fieldname, value=value):
				error = self.refused(PAYEE_READER, "search_documents", {"filters": {fieldname: value}})

				if fieldname in SENSITIVE:
					self.assertEqual(error, _settings_refusal(fieldname, "filter on it"))
				else:
					self.assertEqual(error, f"You are not allowed to filter {PAYEE_DT} on {fieldname}.")

	def test_search_refuses_an_order_on_a_masked_or_sensitive_field(self):
		for fieldname in ("phone", "mobile_no"):
			with self.subTest(fieldname=fieldname):
				error = self.refused(PAYEE_READER, "search_documents", {"order_by": f"{fieldname} asc"})

				if fieldname in SENSITIVE:
					self.assertEqual(error, _settings_refusal(fieldname, "order by it"))
				else:
					self.assertEqual(error, f"You are not allowed to order {PAYEE_DT} by {fieldname}.")

	def test_a_field_not_marked_stays_readable(self):
		"""The control. Without it, a tool that held back every field would pass the rest."""
		result = self.search(
			PAYEE_READER, fields=["name", "email_id"], filters={"email_id": EMAIL}, order_by="email_id asc"
		)

		self.assertEqual(result["rows"][0]["email_id"], EMAIL)
		self.assertEqual(result["restricted_fields"], [])

	def test_the_hint_hides_the_same_fields_the_tools_hide(self):
		for near in ("phon", "mobile_n"):
			with self.subTest(near=near):
				error = self.refused(PAYEE_READER, "search_documents", {"fields": [near]})

				self.assertEqual(error, f"Unknown field {near} on {PAYEE_DT}.")

		self.assertIn(
			"Did you mean email_id", self.refused(PAYEE_READER, "search_documents", {"fields": ["email_i"]})
		)


class TestTotals(SensitiveFieldsTestCase):
	def test_aggregate_refuses_a_sensitive_field_in_a_metric_a_group_and_a_filter(self):
		uses = (
			({"metrics": [{"fn": "sum", "field": "balance"}]}, "sum"),
			({"group_by": ["phone"]}, "group"),
			({"filters": {"phone": PHONE}}, "filter"),
		)
		for args, use in uses:
			with self.subTest(args=args):
				error = self.refused(PAYEE_UNMASKER, "aggregate_documents", args)

				field = "balance" if use == "sum" else "phone"
				self.assertEqual(error, _settings_refusal(field, f"{use} on it"))

	def test_a_refusal_names_the_agent_settings_only_for_a_sensitive_field(self):
		"""The model says who held the field back, as it does for a '<restricted>' value."""
		sensitive = self.refused(PAYEE_READER, "aggregate_documents", {"group_by": ["phone"]})
		masked = self.refused(PAYEE_READER, "aggregate_documents", {"group_by": ["mobile_no"]})

		self.assertIn("The agent settings hold back phone", sensitive)
		self.assertEqual(
			masked, f"mobile_no on {PAYEE_DT} is masked or sensitive, so you cannot group on it."
		)
		self.assertNotIn("agent settings", masked)


class TestSlices(SensitiveFieldsTestCase):
	def test_the_fields_slice_shows_restricted_for_a_sensitive_field(self):
		payload = self.call(PAYEE_READER, "get_document_slice", {"name": PAYEE, "slice": "fields"})
		self.assertTrue(payload["ok"], payload["error"])
		fields = payload["result"]

		self.assertEqual(fields["fields"]["phone"], RESTRICTED)
		self.assertEqual(fields["fields"]["balance"], RESTRICTED)
		self.assertEqual(fields["fields"]["mobile_no"], MASKED)
		self.assertEqual(fields["fields"]["email_id"], EMAIL)
		self.assertEqual(sorted(fields["restricted_fields"]), sorted(SENSITIVE))

		context = self.call(PAYEE_READER, "get_document_context", {"name": PAYEE})
		self.assertTrue(context["ok"], context["error"])
		self.assertEqual(context["result"]["doc"]["phone"], RESTRICTED)
		self.assertIn("phone", context["result"]["doc"]["restricted_fields"])

	def test_the_fields_slice_and_the_context_name_them_too(self):
		payload = self.call(PAYEE_READER, "get_document_slice", {"name": PAYEE, "slice": "fields"})
		self.assertTrue(payload["ok"], payload["error"])
		self.assertEqual(payload["result"]["held_back_by_agent_settings"], ["phone", "balance"])

		# The context shows the identifying fields only, and balance is not one of them.
		context = self.call(PAYEE_READER, "get_document_context", {"name": PAYEE})
		self.assertTrue(context["ok"], context["error"])
		self.assertEqual(context["result"]["doc"]["held_back_by_agent_settings"], ["phone"])

	def test_a_version_row_of_a_sensitive_field_is_withheld(self):
		frappe.db.set_value("DocType", PAYEE_DT, "track_changes", 1)
		frappe.clear_cache(doctype=PAYEE_DT)
		self.addCleanup(frappe.clear_cache, doctype=PAYEE_DT)
		self.addCleanup(frappe.db.rollback)
		frappe.get_doc(
			{
				"doctype": "Version",
				"ref_doctype": PAYEE_DT,
				"docname": PAYEE,
				"data": json.dumps({"changed": [["phone", PHONE, "+971500005678"]]}),
			}
		).insert(ignore_permissions=True)

		with as_user(PAYEE_UNMASKER):
			versions = get_slice(PAYEE_DT, PAYEE, "versions")["versions"]

		changes = [change for version in versions for change in version.get("changes", [])]
		self.assertEqual(changes, [{"field": "phone", "from": RESTRICTED, "to": RESTRICTED}])

	def test_the_versions_slice_names_a_sensitive_field(self):
		frappe.db.set_value("DocType", PAYEE_DT, "track_changes", 1)
		frappe.clear_cache(doctype=PAYEE_DT)
		self.addCleanup(frappe.clear_cache, doctype=PAYEE_DT)
		self.addCleanup(frappe.db.rollback)
		changed = [["phone", PHONE, "+971500005678"], ["email_id", EMAIL, "new@example.com"]]
		frappe.get_doc(
			{
				"doctype": "Version",
				"ref_doctype": PAYEE_DT,
				"docname": PAYEE,
				"data": json.dumps({"changed": changed}),
			}
		).insert(ignore_permissions=True)

		with as_user(PAYEE_UNMASKER):
			result = get_slice(PAYEE_DT, PAYEE, "versions")

		self.assertEqual(result["held_back_by_agent_settings"], ["phone"])


class TestChildRows(SensitiveFieldsTestCase):
	def test_a_child_field_is_hidden_by_its_child_doctypes_row(self):
		"""The row names the child doctype. The parent has no such row for this field."""
		_add_sensitive([(ORDER_ITEM_DT, "item")])

		with as_user(OPEN_USER):
			rows = get_slice(ORDER_DT, ORDER_LIVE, "child_table", table="items")

		self.assertEqual(rows["rows"][0]["item"], RESTRICTED)
		self.assertIn("item", rows["restricted_fields"])
		self.assertEqual(sorted(rows["held_back_by_agent_settings"]), sorted(["item", IBAN_FIELD]))
		self.assertNotIn("FA Widget", frappe.as_json(rows))


class TestLinks(SensitiveFieldsTestCase):
	"""The links slice names linked documents. A held-back field never names one."""

	def setUp(self) -> None:
		super().setUp()
		frappe.get_doc(
			{"doctype": ACCOUNT_DT, "account_label": ACCOUNT, "holder_name": HOLDER, "payee": PAYEE}
		).insert(ignore_permissions=True)
		self.agent = make_matrix_agent(
			[rule(PAYEE_DT, can_read=1), rule(ACCOUNT_DT, can_read=1)], autonomy="Suggest"
		)

	def links(self, doctype: str, name: str, direction: str) -> str:
		payload, _ = call_tool(
			PAYEE_READER,
			"get_document_slice",
			{"doctype": doctype, "name": name, "slice": "links", "direction": direction},
			self.agent.name,
		)
		self.assertTrue(payload["ok"], payload["error"])
		return frappe.as_json(payload["result"])

	def link_counts(self, doctype: str, name: str) -> dict:
		payload, _ = call_tool(
			PAYEE_READER, "get_document_context", {"doctype": doctype, "name": name}, self.agent.name
		)
		self.assertTrue(payload["ok"], payload["error"])
		return payload["result"]["slices"]["links"]

	def test_a_sensitive_link_field_names_no_linked_document(self):
		"""In either direction: from the account, and from the payee it points at."""
		self.assertIn(PAYEE, self.links(ACCOUNT_DT, ACCOUNT, "up"))
		self.assertIn(ACCOUNT, self.links(PAYEE_DT, PAYEE, "down"))
		self.assertIn(ACCOUNT_DT, self.link_counts(PAYEE_DT, PAYEE))

		_add_sensitive([(ACCOUNT_DT, "payee")])

		self.assertNotIn(PAYEE, self.links(ACCOUNT_DT, ACCOUNT, "up"))
		self.assertNotIn(ACCOUNT, self.links(PAYEE_DT, PAYEE, "down"))
		self.assertNotIn(ACCOUNT_DT, self.link_counts(PAYEE_DT, PAYEE))

	def test_a_sensitive_link_field_on_a_child_row_names_no_parent(self):
		"""The row names the child doctype. The parent has no such field."""
		frappe.get_doc({"doctype": BATCH_DT, "batch_label": BATCH, "splits": [{"payee": PAYEE}]}).insert(
			ignore_permissions=True
		)
		self.agent = make_matrix_agent(
			[rule(PAYEE_DT, can_read=1), rule(BATCH_DT, can_read=1)], autonomy="Suggest"
		)
		self.assertIn(BATCH, self.links(PAYEE_DT, PAYEE, "down"))

		_add_sensitive([(SPLIT_DT, "payee")])

		self.assertNotIn(BATCH, self.links(PAYEE_DT, PAYEE, "down"))

	def test_a_sensitive_title_of_a_linked_document_is_left_out(self):
		frappe.db.set_value("DocType", ACCOUNT_DT, "title_field", "holder_name")
		frappe.clear_cache(doctype=ACCOUNT_DT)
		self.addCleanup(frappe.clear_cache, doctype=ACCOUNT_DT)
		self.addCleanup(frappe.db.rollback)
		self.assertIn(HOLDER, self.links(PAYEE_DT, PAYEE, "down"))

		_add_sensitive([(ACCOUNT_DT, "holder_name")])

		linked = self.links(PAYEE_DT, PAYEE, "down")
		self.assertIn(ACCOUNT, linked)
		self.assertNotIn(HOLDER, linked)


class TestReport(SensitiveFieldsTestCase):
	"""A report column does not say which doctype it comes from, so its fieldname decides."""

	def setUp(self) -> None:
		super().setUp()
		_make_payee_report()
		frappe.get_doc(
			{"doctype": ACCOUNT_DT, "account_label": ACCOUNT, "holder_name": HOLDER, "payee": PAYEE}
		).insert(ignore_permissions=True)
		self.agent = make_matrix_agent(
			[rule(PAYEE_DT, can_read=1), rule(REPORT, target_type="Report", can_read=1)], autonomy="Suggest"
		)

	def report(self, user: str) -> dict:
		payload, _ = call_tool(user, "run_report", {"report_name": REPORT}, self.agent.name)
		self.assertTrue(payload["ok"], payload["error"])
		return payload["result"]

	def payee_row(self, result: dict) -> dict:
		return next(row for row in result["rows"] if isinstance(row, dict) and row.get("name") == PAYEE)

	def total_row(self, result: dict) -> list:
		return next(row for row in result["rows"] if isinstance(row, list | tuple))

	def column_index(self, result: dict, fieldname: str) -> int:
		return [column["fieldname"] for column in result["columns"]].index(fieldname)

	def test_a_report_column_of_a_sensitive_field_is_restricted(self):
		result = self.report(PAYEE_READER)

		row = self.payee_row(result)
		self.assertEqual(row["phone"], RESTRICTED)
		self.assertEqual(row["balance"], RESTRICTED)
		# The total row sums the sensitive balance, so it is held back there too.
		total = self.total_row(result)
		self.assertEqual(total[self.column_index(result, "balance")], RESTRICTED)
		self.assertEqual(total[self.column_index(result, "phone")], RESTRICTED)
		self.assertIn("phone", result["restricted_fields"])
		self.assertIn("balance", result["restricted_fields"])
		self.assertEqual(result["held_back_by_agent_settings"], ["phone", "balance"])
		self.assertNotIn(PHONE, frappe.as_json(result))

	def test_a_report_column_of_a_masked_field_is_restricted(self):
		result = self.report(PAYEE_READER)

		self.assertEqual(self.payee_row(result)["mobile_no"], RESTRICTED)
		self.assertIn("mobile_no", result["restricted_fields"])
		self.assertNotIn("mobile_no", result["held_back_by_agent_settings"])

	def test_a_report_column_named_like_another_doctypes_sensitive_field_is_restricted(self):
		"""holder_name comes from the account, through a join in a report on the payee."""
		self.assertEqual(self.payee_row(self.report(PAYEE_READER))["holder_name"], HOLDER)

		_add_sensitive([(ACCOUNT_DT, "holder_name")])

		result = self.report(PAYEE_READER)
		self.assertEqual(self.payee_row(result)["holder_name"], RESTRICTED)
		self.assertIn("holder_name", result["restricted_fields"])
		self.assertIn("holder_name", result["held_back_by_agent_settings"])

	def test_a_held_back_row_key_that_is_not_a_column_is_restricted(self):
		"""A script report can return dict rows with more keys than columns."""
		columns = [{"fieldname": "name", "label": "Name", "fieldtype": "Data"}]
		rows = [{"name": PAYEE, "phone": PHONE, "email_id": EMAIL, "mobile_no": None}]
		frappe.db.set_value("Report", REPORT, {"report_type": "Script Report", "query": None})

		with patch.object(Report, "execute_script", return_value=(columns, rows)):
			result = self.report(PAYEE_READER)

		row = self.payee_row(result)
		self.assertEqual(row["phone"], RESTRICTED)
		self.assertEqual(row["email_id"], EMAIL)
		self.assertIn("phone", result["restricted_fields"])
		self.assertIn("phone", result["held_back_by_agent_settings"])
		# An empty key tells nothing, so it is not named.
		self.assertNotIn("mobile_no", result["restricted_fields"])
		self.assertNotIn(PHONE, frappe.as_json(result))

	def test_a_plain_report_column_and_an_unmasked_column_stay_readable(self):
		"""The control: a report that held back every column would pass the rest."""
		reader = self.report(PAYEE_READER)
		self.assertEqual(self.payee_row(reader)["email_id"], EMAIL)
		self.assertNotIn("email_id", reader["restricted_fields"])

		unmasker = self.report(PAYEE_UNMASKER)
		self.assertEqual(self.payee_row(unmasker)["mobile_no"], MOBILE)
		self.assertNotIn("mobile_no", unmasker["restricted_fields"])


class TestMeta(SensitiveFieldsTestCase):
	def test_the_meta_names_no_masked_or_sensitive_field(self):
		payload = self.call(PAYEE_READER, "get_doctype_meta", {})
		self.assertTrue(payload["ok"], payload["error"])
		meta = payload["result"]

		listed = [field["fieldname"] for field in meta["fields"]] + meta["restricted_fields"]
		for fieldname in ("phone", "balance", "mobile_no"):
			with self.subTest(fieldname=fieldname):
				self.assertNotIn(fieldname, listed)
		self.assertIn("email_id", [field["fieldname"] for field in meta["fields"]])

	def test_the_meta_still_lists_a_field_above_the_permlevel(self):
		agent = make_matrix_agent([rule(ORDER_DT, can_read=1)], autonomy="Suggest")
		payload, _ = call_tool(RESTRICTED_USER, "get_doctype_meta", {"doctype": ORDER_DT}, agent.name)
		self.assertTrue(payload["ok"], payload["error"])

		self.assertIn("internal_rate", payload["result"]["restricted_fields"])
		# The fixtures mark the order's IBAN sensitive, so it is not named at all.
		self.assertNotIn(IBAN_FIELD, frappe.as_json(payload["result"]))


class TestTimeline(SensitiveFieldsTestCase):
	"""A comment or an email can quote a held-back value. The timeline does not repeat it."""

	def timeline_result(self) -> dict:
		payload = self.call(PAYEE_READER, "get_document_slice", {"name": PAYEE, "slice": "timeline"})
		self.assertTrue(payload["ok"], payload["error"])
		return payload["result"]

	def timeline(self) -> str:
		return frappe.as_json(self.timeline_result())

	def assert_held_back(self, timeline: str) -> None:
		self.assertNotIn(PHONE, timeline)
		self.assertIn(RESTRICTED, timeline)
		self.assertIn(EMAIL, timeline)
		if _get_doc_masks():
			# Before Frappe 16.50, get_doc masks the field for this user, so the
			# timeline cannot know the value to hide.
			return
		self.assertNotIn(MOBILE, timeline)

	def test_a_comment_quoting_a_held_back_value_shows_restricted(self):
		make_comment(PAYEE_DT, PAYEE, f"Call {PHONE} or {MOBILE}, or mail {EMAIL}.")

		self.assert_held_back(self.timeline())

	def test_an_email_quoting_a_held_back_value_shows_restricted(self):
		frappe.get_doc(
			{
				"doctype": "Communication",
				"communication_type": "Communication",
				"communication_medium": "Email",
				"sent_or_received": "Received",
				"sender": EMAIL,
				"subject": f"New number {PHONE}",
				"content": f"Mobile {MOBILE}. Reply to {EMAIL}.",
				"reference_doctype": PAYEE_DT,
				"reference_name": PAYEE,
			}
		).insert(ignore_permissions=True)

		self.assert_held_back(self.timeline())

	def test_the_timeline_names_the_sensitive_fields_it_hid(self):
		"""The masked mobile number is hidden too, but the user's permissions hold it back."""
		make_comment(PAYEE_DT, PAYEE, "Nothing held back here.")
		self.assertEqual(self.timeline_result()["held_back_by_agent_settings"], [])

		make_comment(PAYEE_DT, PAYEE, f"Call {PHONE} or {MOBILE}, or mail {EMAIL}.")
		self.assertEqual(self.timeline_result()["held_back_by_agent_settings"], ["phone"])

	def test_a_value_under_four_characters_or_a_select_value_is_not_scrubbed(self):
		"""A short value or a fixed option would be replaced in every sentence that holds it."""
		frappe.db.set_value(PAYEE_DT, PAYEE, {"phone": "123", "payee_type": "Contractor"})
		_add_sensitive([(PAYEE_DT, "payee_type")])
		make_comment(PAYEE_DT, PAYEE, "The Contractor called from extension 123.")

		timeline = self.timeline()

		self.assertIn("extension 123", timeline)
		self.assertIn("The Contractor called", timeline)

	def test_a_whole_number_amount_is_hidden_without_its_decimals(self):
		"""A Currency value reads 12500.0. A comment writes 12500."""
		frappe.db.set_value(PAYEE_DT, PAYEE, "balance", 12500)
		make_comment(PAYEE_DT, PAYEE, "The balance is 12500 AED.")

		timeline = self.timeline()

		self.assertNotIn("12500", timeline)
		self.assertIn(f"The balance is {RESTRICTED} AED.", timeline)

	def test_a_value_above_the_users_permlevel_is_hidden_in_the_timeline(self):
		"""The order's internal rate is at permlevel 1. One user reads it, the other does not."""
		make_comment(ORDER_DT, ORDER_LIVE, f"We agreed {ORDER_RATE} with the vendor.")

		with as_user(RESTRICTED_USER):
			hidden = frappe.as_json(get_slice(ORDER_DT, ORDER_LIVE, "timeline"))
		with as_user(OPEN_USER):
			shown = frappe.as_json(get_slice(ORDER_DT, ORDER_LIVE, "timeline"))

		self.assertNotIn(ORDER_RATE, hidden)
		self.assertIn(f"We agreed {RESTRICTED} with the vendor.", hidden)
		self.assertIn(ORDER_RATE, shown)


class TestToolDescriptions(AgentTestCase):
	def test_the_read_tool_descriptions_name_the_agent_settings(self):
		descriptions = {
			tool["tool_name"]: tool["description"] for tool in READ_TOOLS + AGGREGATE_TOOLS + CONTEXT_TOOLS
		}
		expected = {
			"search_documents": "held_back_by_agent_settings names the fields the agent settings hold back",
			"aggregate_documents": "sees masked, or that the agent settings hold back are refused",
			"get_doctype_meta": "Fields masked for the user or held back by the agent settings are left out",
			"run_report": "restricted_fields and held_back_by_agent_settings name them",
			"get_document_slice": "a value of the document's held-back fields shows as '<restricted>'",
		}
		for tool, sentence in expected.items():
			with self.subTest(tool=tool):
				self.assertIn(sentence, descriptions[tool])

	def test_a_stored_tool_description_keeps_restricted_and_untrusted(self):
		"""Frappe's sanitizer drops a tag it does not know, so the stored description lost
		'<restricted>' and '<untrusted>', and the next migrate saved the row again."""
		marks = {
			"search_documents": ("<restricted>",),
			"run_report": ("<restricted>",),
			"read_document": ("<untrusted>",),
			"get_document_slice": ("<restricted>", "<untrusted>"),
		}
		sync_tools()
		for tool, words in marks.items():
			with self.subTest(tool=tool):
				description = frappe.db.get_value("Agent Tool", tool, "description")
				for word in words:
					self.assertIn(word, description)

		modified = {tool: frappe.db.get_value("Agent Tool", tool, "modified") for tool in marks}
		sync_tools()
		self.assertEqual(
			{tool: frappe.db.get_value("Agent Tool", tool, "modified") for tool in marks}, modified
		)

		with open(
			frappe.get_app_path("frappe_agents", "frappe_agents", "doctype", "agent_tool", "agent_tool.json")
		) as f:
			fields = {field["fieldname"]: field for field in json.load(f)["fields"]}
		self.assertEqual(fields["description"].get("ignore_xss_filter"), 1)


def _settings_refusal(fieldname: str, use: str) -> str:
	return f"The agent settings hold back {fieldname} on {PAYEE_DT}, so you cannot {use}."


def _make_payee_report() -> None:
	"""A query report on the payee, with a column joined from the account and a total row."""
	columns = (
		("name", "Name", "Link", PAYEE_DT),
		("phone", "Phone", "Data", None),
		("mobile_no", "Mobile No", "Data", None),
		("email_id", "Email Id", "Data", None),
		("balance", "Balance", "Currency", None),
		("holder_name", "Holder Name", "Data", None),
	)
	frappe.get_doc(
		{
			"doctype": "Report",
			"report_name": REPORT,
			"ref_doctype": PAYEE_DT,
			"report_type": "Query Report",
			"module": "Custom",
			"is_standard": "No",
			"add_total_row": 1,
			"query": (
				"select p.name, p.phone, p.mobile_no, p.email_id, p.balance, a.holder_name "
				f"from `tab{PAYEE_DT}` p left join `tab{ACCOUNT_DT}` a on a.payee = p.name "
				"order by p.name"
			),
			"columns": [
				{"fieldname": fieldname, "label": label, "fieldtype": fieldtype, "options": options}
				for fieldname, label, fieldtype, options in columns
			],
		}
	).insert(ignore_permissions=True)


def _get_doc_masks() -> bool:
	"""Whether this Frappe masks a masked field in get_doc for the reader."""
	with as_user(PAYEE_READER):
		return frappe.get_doc(PAYEE_DT, PAYEE).mobile_no != MOBILE


def _add_sensitive(pairs: list) -> None:
	"""More Sensitive Fields rows inside a test. `_mark_sensitive` already clears the cache after it."""
	settings = frappe.get_doc("Agent Settings")
	for document_type, fieldname in pairs:
		settings.append("sensitive_fields", {"document_type": document_type, "fieldname": fieldname})
	settings.flags.ignore_permissions = True
	settings.save(ignore_permissions=True)
	frappe.clear_document_cache("Agent Settings", "Agent Settings")


def _mark_sensitive(test: AgentTestCase) -> None:
	"""Add the payee rows to Agent Settings → Sensitive Fields for this test only.

	The Single is cached, so the cache is cleared again after the rollback, or the
	rows would outlive this test in every later one.
	"""
	_add_sensitive([(PAYEE_DT, fieldname) for fieldname in SENSITIVE])
	test.addCleanup(frappe.clear_document_cache, "Agent Settings", "Agent Settings")
	test.addCleanup(frappe.db.rollback)


def _ensure_payee_doctype() -> None:
	for role in (READER_ROLE, UNMASKER_ROLE):
		if not frappe.db.exists("Role", role):
			frappe.get_doc({"doctype": "Role", "role_name": role, "desk_access": 1}).insert(
				ignore_permissions=True
			)

	_make_doctype(
		PAYEE_DT,
		"payee_name",
		fields=[
			{
				"fieldname": "payee_name",
				"fieldtype": "Data",
				"label": "Payee Name",
				"reqd": 1,
				"unique": 1,
				"in_list_view": 1,
			},
			{"fieldname": "phone", "fieldtype": "Data", "label": "Phone", "in_list_view": 1},
			{"fieldname": "mobile_no", "fieldtype": "Data", "label": "Mobile No", "mask": 1},
			{"fieldname": "email_id", "fieldtype": "Data", "label": "Email Id"},
			{"fieldname": "balance", "fieldtype": "Currency", "label": "Balance"},
		],
		permissions=[
			{"role": "System Manager", "read": 1, "write": 1, "create": 1, "delete": 1},
			{"role": READER_ROLE, "read": 1, "report": 1},
			{"role": UNMASKER_ROLE, "read": 1, "report": 1, "mask": 1},
		],
	)

	# Added after the doctype was first made, so it comes as an append.
	_append_fields(
		PAYEE_DT,
		[
			{
				"fieldname": "payee_type",
				"fieldtype": "Select",
				"label": "Payee Type",
				"options": "\nSupplier\nContractor",
			}
		],
	)

	_make_user(PAYEE_READER, "Payee Reader", ["Agent User", READER_ROLE])
	_make_user(PAYEE_UNMASKER, "Payee Unmasker", ["Agent User", UNMASKER_ROLE])


def _ensure_account_doctype() -> None:
	"""An account that links to a payee, with a holder name to title it by."""
	_make_doctype(
		ACCOUNT_DT,
		"account_label",
		fields=[
			{"fieldname": "account_label", "fieldtype": "Data", "label": "Account", "reqd": 1, "unique": 1},
			{"fieldname": "holder_name", "fieldtype": "Data", "label": "Holder Name"},
			{"fieldname": "payee", "fieldtype": "Link", "label": "Payee", "options": PAYEE_DT},
		],
		permissions=[
			{"role": "System Manager", "read": 1, "write": 1, "create": 1, "delete": 1},
			{"role": READER_ROLE, "read": 1, "report": 1},
			{"role": UNMASKER_ROLE, "read": 1, "report": 1, "mask": 1},
		],
	)


def _ensure_batch_doctypes() -> None:
	"""A batch whose child rows link to payees."""
	_make_child_doctype(
		SPLIT_DT,
		fields=[{"fieldname": "payee", "fieldtype": "Link", "label": "Payee", "options": PAYEE_DT}],
	)
	_make_doctype(
		BATCH_DT,
		"batch_label",
		fields=[
			{"fieldname": "batch_label", "fieldtype": "Data", "label": "Batch", "reqd": 1, "unique": 1},
			{"fieldname": "splits", "fieldtype": "Table", "label": "Splits", "options": SPLIT_DT},
		],
		permissions=[
			{"role": "System Manager", "read": 1, "write": 1, "create": 1, "delete": 1},
			{"role": READER_ROLE, "read": 1, "report": 1},
			{"role": UNMASKER_ROLE, "read": 1, "report": 1, "mask": 1},
		],
	)
