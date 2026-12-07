# Built-in tools

Seventeen tools ship with the app. You do not grant them one by one. You write
access rules, and the rules decide which tools an agent is offered — see
[What an agent may reach](access.md).

This page is the reference for what each one does, so you can read an audit row
or a chat log and know what happened.

## Capability classes

Every tool carries a capability. An agent's **Autonomy** sets the highest class
it may call at all.

| Class | Ships | Means |
|---|---|---|
| **Read** | 11 tools | Looks at data. Changes nothing. |
| **Draft** | 6 tools | Writes a draft, or writes a proposal. Commits nothing. |
| **Write** | none | Reserved for tools another app registers. |
| **Submit** | none, ever | No tool may hold it. Agents do not submit. |

Two things follow from that table, and both matter when you configure an agent:

- **Draft and Write autonomy currently reach the same tools**, because nothing
  that ships is Write class. Pick Draft.
- **Submit is not a class you can grant.** It exists so that the gate has
  something to refuse. Committing a document is
  [an approval](approvals.md), always.

A tool call is refused unless the capability passes, the access rules allow the
verb on that target, and the running user's own frappe permission allows it.
Every refusal is audited.

## Read

| Tool | Does |
|---|---|
| `find_doctypes` | Lists the doctypes this agent may work with and what it may do with each. Usually its first call. |
| `search_documents` | Lists documents of one doctype. Returns only rows and fields the running user may read. |
| `aggregate_documents` | Counts, sums, averages, minimums and maximums over one doctype, grouped or not. Needs the running user's **Report** permission on the doctype. |
| `get_doctype_meta` | Describes a doctype's fields, so the model can build a correct search or draft. |
| `run_report` | Runs a saved Frappe report as the running user and returns its columns and rows, capped. |
| `read_document` | Reads an attached file and reports what it says. Needs **May Read Files**. |
| `get_document_context` | The entry point for a question about one document: core fields plus the shape of what is attached to it, as counts. |
| `get_document_slice` | Reads one part of a document after the context call said it was worth reading. |
| `list_site_doctypes` | Lists the doctypes on the site, for naming real records in a blueprint. |
| `list_site_reports` | Lists the saved reports the running user may run. |
| `describe_site_doctype` | Describes one doctype's fields for a blueprint. |

The last three exist for the **Agents Builder** and are not offered to an
ordinary agent.

On a doctype with an active Workflow, `search_documents`, `get_document_context`
and the fields and links slices also give each document's `workflow_state`.
`status_word` stays DRAFT, SUBMITTED or CANCELLED.

`search_documents` returns `<restricted>` for a field the running user may not
read, sees masked, or that is in **Agent Settings → Sensitive Fields**, and
lists the last kind in `held_back_by_agent_settings`. A user who holds the
**Mask** right at the field's permlevel gets the masked field's value, as in the
Desk. A sensitive field is `<restricted>` for every user, also one who reads it
in the Desk. `search_documents` refuses such a field in a filter or an order.
`aggregate_documents` refuses it in a total, a group or a filter. For a sensitive
field, the refusal says that the agent settings hold it back.
`get_document_context` and the slices show `<restricted>` for a sensitive field
and `<masked>` for a masked one, and list the sensitive ones in
`held_back_by_agent_settings`. The links slice does not follow a held-back Link
field, in either direction, and it leaves out a linked document's title when
the title field is held back.

The timeline slice shows `<restricted>` in place of each value of the
document's held-back fields in comment and email text: fields above the user's
permlevel, masked or sensitive, with a value of 4 characters or more, not Select
or Check. It matches the exact text only, so a number written with spaces stays.
A whole-number amount also matches without its decimals: 12500 for 12500.0. The
timeline and the versions slice list the sensitive fields they hold back in
`held_back_by_agent_settings`.
On Frappe before v16.50 the document read masks a masked field, so its value is
not hidden in the timeline.

`run_report` shows `<restricted>` in every row of a column whose fieldname is
masked for the user on the report's doctype, or is named in any Sensitive Fields
row, whatever its doctype: a report column does not say which doctype it comes
from. `restricted_fields` and `held_back_by_agent_settings` name those columns.
A script report row can carry keys that are not columns. A held-back key with a
value shows `<restricted>` too, and is named in the same lists.
A column renamed in the report's query is not caught. `get_doctype_meta` leaves
masked and sensitive fields out.

An unknown field name in `search_documents` or `aggregate_documents` gets a
hint after the error: the nearest fields the running user may read, or why a
child-table field cannot be used. The hint never names a field above the user's
permlevel, a field masked for them, or a field in
**Agent Settings → Sensitive Fields**.

`get_document_context` before `get_document_slice` is the deliberate shape: the
model is told what exists as counts, then asks for one slice, instead of being
handed a document dump it did not need.

### Totals and grouping

`aggregate_documents` answers "how many" and "how much". The database adds the
numbers up, so the total is right however many documents match. A sum the model
makes from a page of `search_documents` rows is wrong when there are more rows
than the page.

- It groups by up to two fields. A date groups by `day`, `month`, `quarter` or
  `year`, written `posting_date:month`.
- It counts only documents the running user may read. User Permissions apply.
- On a doctype that has a per-row permission check from an app, it checks each
  document before it counts it. It checks up to 5,000 documents. When more
  match, it refuses and asks for narrower filters. It never gives a total over
  part of the data.
- It refuses a field the running user may not read, sees masked, or that is in
  **Agent Settings → Sensitive Fields**, in a total, a group or a filter. A total
  cannot show `<restricted>` the way a list can.
- It leaves cancelled documents out unless the call asks for them.
- When money is in more than one currency, it splits the total by currency. It
  does not convert currencies.

- With `chart`, it also returns a bar, line, pie or donut chart of the groups.
  The chart is built from the totals, never from numbers the model writes. See
  [Charts](chat.md#charts).

The access rule's **Max Rows per Call** limits the number of groups it returns.
The audit row names the doctype and the number of documents counted, not the
documents.

## Draft

| Tool | Does |
|---|---|
| `create_draft` | Creates one document as a draft, under the running user's own create permission. |
| `create_drafts` | Creates many drafts of one doctype in one call, each row on its own savepoint. |
| `update_draft` | Changes a document that is still a draft. Refuses submitted and cancelled documents. |
| `propose_submit` | Records a pending Agent Action asking a person to submit a draft. Submits nothing. |
| `propose_cancel` | Records a pending Agent Action asking a person to cancel a submitted document. Cancels nothing. |
| `extract_document` | Turns an attached PDF or image into a draft for review. See [Document extraction](extraction.md). |

`update_draft` defaults to drafts the agent itself created. A rule may widen it
to any draft.

The two `propose_*` tools are the only route to a submitted document, and they
produce a row, not a change.

## Reading a tool call

Open any row under **Agents → Activity → Tool Calls**, or expand a call in chat.
You get the tool, its arguments, the outcome, a summary of the result, the
documents touched, and how long it took.

Three outcomes:

- **Success** — it ran.
- **Denied** — a permission, a rule, the capability gate, or the kill switch
  refused it. The error says which.
- **Error** — it ran and failed.

Sensitive values read `[redacted]`. What the call *did* stays legible. See
[How the agent is held to account](governance.md).

## Tools from other apps

**Agent Tool** rows carry a `provider_app`. Another Frappe app can register a
tool, and it passes through the same capability gate, the same chokepoint and
the same audit row as a built-in one.

An agent's **Tools** table is for those. The generic tools are offered by the
access rules and are not selected there.
