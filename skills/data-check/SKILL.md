---
name: data-check
description: How to double-check numbers before reporting them, using the eval tool to recompute totals, averages and percentages.
---

# Data check

Use this whenever an answer contains a number you derived: a total, an average, a percentage, a difference.

1. Put the raw values into an `eval` call as a JavaScript array or object.
2. Recompute the figure in code. Don't do the arithmetic in your head.
3. If your figure and the computed one differ, use the computed one and say you corrected it.
4. Round only at the end, and say how you rounded.

Example:

```js
const orders = [120.5, 99.9, 310];
const total = orders.reduce((a, b) => a + b, 0);
({ total, average: total / orders.length });
```
