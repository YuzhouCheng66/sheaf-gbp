# The Value of a Ranking in Audited Expert Routing

[Full PDF, 121 pages](main.pdf) · [LaTeX](main.tex) · [Table sources](tables/)

This extended manuscript studies when a ranking can reduce paid expert calls under an audit rule. It includes a learned restriction trained from local context. The intervention, paid validation and deployment experiments use different batches from the [earlier shared-key study](../two_hop/).

| Question | Manuscript and results |
|---|---|
| What happens when a source or worker changes? | [Cross-source comparison](keyresults.tex), [worker study](worker.tex), [matched worker table](tables/worker_matched.tex) |
| Does a restriction change the value of a query? | [Representation](representation.tex), [learned restriction](neural_math.tex) and [service costs](tables/neuralclock.tex) |
| Does the change transfer to natural question groups? | [Transfer protocol](fresh_data.tex), [comparison](tables/freshcomp.tex) and [measured service time](tables/freshclock.tex) |
| How much does validation cost? | [Reserve](tables/reserveclock.tex), [reuse](tables/reuseclock.tex) and [prospective routing](tail_data.tex) |
| What changes when the ranking is updated? | [Calls, correct answers and cost](tables/tailclock.tex) and [sensitivity](tables/tailsense.tex) |

These are the numerical tables that feed the archived PDF. This entry does not include the separate model and per-request replay archive. The [two-hop experimental directory](../../experiments/relay/) documents the predecessor and cannot reproduce the later tests on its own.

## Build

Run `latexmk -pdf -halt-on-error main.tex` in a scratch copy of this directory with TeX Live and BibTeX. All typesetting inputs are included.
