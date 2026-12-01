# Copyright (c) 2026, Malik AlZubaidi and contributors
# For license information, please see LICENSE

"""A hint after an unknown field name.

A model that guesses a fieldname gets "Unknown field" and often guesses again,
or gives up. The read tools add the nearest real fieldnames, or say why a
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
	ORDER_ITEM_DT,
	PERMLEVEL_ROLE,
	READER_ROLE,
	RESTRICTED_USER,
	TICKET_DT,
	VENDOR_DT,
	AgentTestCase,
	_make_doctype,
	call_tool,
	make_matrix_agent,
	rule,
)

ADMIN = "Administrator"
# A doctype whose child table is above permlevel 0. No shared fixture has one.
SHEET_DT = "FA Test Hint Sheet"
STATUS_WORD_HINT = "status_word is not a field. Use docstatus: 0 draft, 1 submitted, 2 cancelled."


class TestFieldHints(AgentTestCase):
	def setUp(self) -> None:
		super().setUp()
		frappe.cache.delete_keys("masked_fields::")
		_ensure_sheet()
		doctypes = ("ToDo", "Contact", TICKET_DT, ORDER_DT, VENDOR_DT, SHEET_DT)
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

		# The tool's own text stays first. The hint follows it.
		self.assertTrue(
			error.startswith("Unknown filter field descripton on ToDo. Did you mean description"), error
		)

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

		self.assertEqual(error, f"Unknown field status_word on ToDo. {STATUS_WORD_HINT}")

	def test_status_word_gets_one_text_on_every_path(self):
		"""A total has no result rows, and an order_by does not filter, so one text fits every path."""
		paths = (
			("search_documents", {"filters": {"status_word": "DRAFT"}}),
			("search_documents", {"order_by": "status_word"}),
			("aggregate_documents", {"filters": {"status_word": "DRAFT"}}),
			("aggregate_documents", {"group_by": ["status_word"]}),
			("aggregate_documents", {"metrics": [{"fn": "max", "field": "status_word"}]}),
		)
		for tool, args in paths:
			with self.subTest(tool=tool, args=args):
				error = self.error(ADMIN, tool, {"doctype": "ToDo", **args})
				self.assertTrue(error.endswith(f"status_word on ToDo. {STATUS_WORD_HINT}"), error)
				self.assertNotIn("every result row", error)

	def test_a_field_the_user_cannot_read_is_never_named(self):
		"""secret_note and the order rows' unit_cost are at permlevel 1."""
		self.assertIn(
			"Did you mean secret_note", self.search_error(OPEN_USER, TICKET_DT, filters={"secret_not": 1})
		)
		self.assertNotIn(
			"secret_note", self.search_error(RESTRICTED_USER, TICKET_DT, filters={"secret_not": 1})
		)
		other_callers = (
			("search_documents", {"fields": ["secret_not"]}),
			("search_documents", {"order_by": "secret_not"}),
			("aggregate_documents", {"group_by": ["secret_not"]}),
		)
		for tool, args in other_callers:
			with self.subTest(tool=tool, args=args):
				args = {"doctype": TICKET_DT, **args}
				self.assertIn("Did you mean secret_note", self.error(OPEN_USER, tool, args))
				self.assertNotIn("secret_note", self.error(RESTRICTED_USER, tool, args))

		child = {"filters": {"items.unit_cost": 1}}
		self.assertIn("Its rows have unit_cost.", self.search_error(OPEN_USER, ORDER_DT, **child))
		error = self.search_error(RESTRICTED_USER, ORDER_DT, **child)
		self.assertIn("items is a child table", error)
		self.assertNotIn("Its rows have", error)

	def test_a_child_table_the_user_cannot_read_is_never_named(self):
		"""The sheet's lines table is at permlevel 1."""
		child = {"filters": {"lines.item": 1}}
		self.assertIn(
			f"lines is a child table ({ORDER_ITEM_DT}).", self.search_error(OPEN_USER, SHEET_DT, **child)
		)
		self.assertNotIn("lines", hint(self.search_error(RESTRICTED_USER, SHEET_DT, **child)))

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


def _ensure_sheet() -> None:
	_make_doctype(
		SHEET_DT,
		"sheet_title",
		fields=[
			{"fieldname": "sheet_title", "fieldtype": "Data", "label": "Title", "reqd": 1, "unique": 1},
			{
				"fieldname": "lines",
				"fieldtype": "Table",
				"label": "Lines",
				"options": ORDER_ITEM_DT,
				"permlevel": 1,
			},
		],
		permissions=[
			{"role": "System Manager", "read": 1, "write": 1, "create": 1, "delete": 1},
			{"role": READER_ROLE, "read": 1, "write": 0, "create": 0, "delete": 0},
			{"role": PERMLEVEL_ROLE, "read": 1, "write": 0, "create": 0, "delete": 0},
			{"role": PERMLEVEL_ROLE, "read": 1, "permlevel": 1, "write": 0, "create": 0, "delete": 0},
		],
	)
