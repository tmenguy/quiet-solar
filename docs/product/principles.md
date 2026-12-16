# Quiet Solar's principles

What every task respects. A task that goes against one is the maintainer's
decision, never an agent's. When two of them conflict, the first one wins.

1. **People's needs come first, met with no more energy than they take.** A
   need that is predicted (tomorrow's trip is 20 km) gets what it takes, with
   the margin that makes it safe, and no more. What a user asks for by hand (a
   full car, a climate turned on) is served as asked, whatever was predicted.
   - Forbids: missing a need to save energy or money; delaying, reducing or
     undoing a request made by hand; serving a predicted need well beyond what
     it takes, unless the energy would be lost.
   - Exception: the electrical limits of the home (breaker, phases, battery),
     and what the house can really supply during an outage.
2. **Autonomy first, then cost, both over the time ahead.** Between two plans
   that serve the needs, take the one that buys the least from the grid over
   the whole forecast, not at this moment. At equal autonomy, take the cheapest:
   filling the battery now from a cheap grid is right when that energy would
   have been bought later, at a higher price.
   - Forbids: buying more from the grid over the forecast in order to pay less,
     the battery's own losses aside; judging a plan on the present moment alone.
3. **Users can trust it.** It does what it announced, every day, also when a
   sensor, a forecast or a device stops answering.
   - Forbids: failing silently; a commitment missed without telling the user;
     depending on one source with no fallback.
4. **It learns how people live, to serve the first two.** Observe and predict
   the real habits rather than ask for settings.
   - Forbids: a prediction that overrides what the user explicitly asked.
5. **It works in any home.** Never made for one family only. Supporting a
   product that anyone can buy is not a particular case; what is forbidden is
   the equipment, the names or the habits of one home.
   - Forbids: a name, a device, a habit or a value of one home in the code; what
     differs from one home to another is configured or observed.
6. **It follows Home Assistant.** Its recommendations and its evolutions, as
   closely as possible.
   - Forbids: going around a Home Assistant mechanism without a stated reason;
     adding a use of something it has deprecated.

## The spirit

Quiet Solar should be fun: for those who develop it, and for the family that
lives with it. This is a direction for choices, not a rule: no review reports
it.

## How the code serves them

The design pages explain it: [observe, predict, optimize](principles/observe-predict-optimize.md),
[strategic and tactical control](principles/strategic-tactical-control.md),
[event-driven with a fallback](principles/event-driven-with-fallback.md),
[hysteresis and switching cost](principles/hysteresis-and-switching-cost.md),
[power consign and efficiency](principles/power-consign-and-efficiency.md),
[the two layers](principles/two-layer-boundary.md).
