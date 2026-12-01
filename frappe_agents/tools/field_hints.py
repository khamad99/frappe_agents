"""A hint after an unknown fieldname: the nearest fields the user may read.

A model that guesses a fieldname wrong gets one more sentence after the tool's
own text, so it can retry with the right name. The hint names only fields the
running user may read: a field above their permlevel, masked for them, or marked
sensitive in Agent Settings is left out, because a name alone says the field
exists. It reads meta only, never data.
"""

from difflib import get_close_matches
from typing import Any

import frappe
from frappe.model import no_value_fields, table_fields
from frappe.utils import cint

from frappe_agents.context.slices import masked_fieldnames
from frappe_agents.extraction.gate import sensitive_fieldnames

STATUS_WORD = "status_word"
MAX_SUGGESTIONS = 3
CUTOFF = 0.6


def field_hint(
	meta: Any, fieldname: str, allowed_levels: list, standard: Any = (), status_word_in_rows: bool = True
) -> str:
	"""One sentence to append to an "unknown field" error, or "" when nothing is near.

	`standard` are the names the calling tool takes besides the doctype's own fields.
	`status_word_in_rows` is False for a tool whose result has no status_word, such as a total.
	"""
	head, _, tail = fieldname.partition(".")
	if tail:
		table = _readable(meta, allowed_levels, table_fields).get(head)
		if table:
			return _child_table_hint(meta, table, tail, allowed_levels)
	if fieldname == STATUS_WORD:
		if status_word_in_rows:
			return f"{STATUS_WORD} is in every result row. It is not a field: filter on docstatus."
		return f"{STATUS_WORD} is not a field: use docstatus."

	fields = _readable(meta, allowed_levels)
	by_label = [df for df in fields.values() if df.label and frappe.scrub(df.label) == fieldname]
	if by_label:
		return "Did you mean " + ", ".join(f"{df.fieldname} ({df.label})" for df in by_label) + "?"

	near = get_close_matches(fieldname, [*fields, *standard], n=MAX_SUGGESTIONS, cutoff=CUTOFF)
	if near:
		return f"Did you mean {', '.join(near)}?"
	return ""


def with_hint(
	text: str,
	meta: Any,
	fieldname: str,
	allowed_levels: list,
	standard: Any = (),
	status_word_in_rows: bool = True,
) -> str:
	"""The tool's own text first, then the hint when there is one."""
	hint = field_hint(meta, fieldname, allowed_levels, standard, status_word_in_rows)
	return f"{text} {hint}" if hint else text


def _child_table_hint(meta: Any, table: Any, child_field: str, allowed_levels: list) -> str:
	hint = (
		f"{table.fieldname} is a child table ({table.options}). "
		"This tool cannot filter or select a child-table field."
	)
	# A child row's permlevel is checked against the parent's permissions.
	if child_field in _readable(frappe.get_meta(table.options), allowed_levels):
		hint += f" Its rows have {child_field}."
	return hint


def _readable(meta: Any, allowed_levels: list, fieldtypes: Any = None) -> dict:
	"""The fields this user may read, by fieldname: value fields, or only `fieldtypes`."""
	hidden = masked_fieldnames(meta) | sensitive_fieldnames(meta.name)
	readable = {}
	for df in meta.fields:
		if fieldtypes is not None and df.fieldtype not in fieldtypes:
			continue
		if fieldtypes is None and df.fieldtype in no_value_fields:
			continue
		if cint(df.permlevel) in allowed_levels and df.fieldname not in hidden:
			readable[df.fieldname] = df
	return readable
