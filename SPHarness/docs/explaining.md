# Explaining a question on request

Read this when the user's answer to a question is a doubt. The agents
that ask the user (the planners and the implement agents) apply it to
any question they ask: an intake question, a `discuss` batch, an
alignment question, a code-review decision, a follow-up filing
question, a routine question too.

## The trigger

A request to explain is a free answer that is a doubt, in any words or
language: "explain", "not clear", "why?", "?", or the same in the
user's language — not only the word the question's line names. It may
be about one question or several questions of a batch.

## What to do

1. Keep the clear answers: record them as usual. A free answer that
   mixes both ("not clear for the second, otherwise the first option")
   gets both: the clear part is recorded, the doubt is explained.
2. For each unclear question, explain it and each of its options:
   - where the decision sits (in the story, the code or the review);
   - one concrete case walked step by step (input → what happens →
     result);
   - what each option changes in it;
   - with the real names from the code and a small text diagram.

   Do not send the same options again without that.
3. For several moving parts, or whenever the user asks, build a
   self-contained interactive HTML page instead: a diagram of the parts,
   a step-through of the case, a toggle between the options; inline CSS
   and JS, no network. Write it to
   `.sph/explain/<prefix>-<N>-<slug>.html` (gitignored), give its path,
   and publish it with the artifact tool when the session has one.
4. Then ask only those questions again, with their options, in the form
   the prompt gives them (the alignment check keeps its own: no
   recommended label, `Don't care, follow the plan` last).
