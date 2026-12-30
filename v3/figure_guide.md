To draw data or a curve, end the array with one figure command: {"op":"figure","code":"..."}. Statements, separated by ;
- title("words")
- plot(x, y) for lists, or plot(x, y, f) with f = fit_line, fit_poly or fit_curve of the same x and y. Error bars come from err.
- residuals(f) adds what is left after the fit.
- curve(expression, variable, from, to) draws a formula. A fifth argument names y, as in V_out/V_in.
- mark(value) points at the curve.
- label(x, "words") names an axis.
- show(a, b) writes results with their unit and uncertainty.
Any value can end in a unit: plot(t in ms, V), show(k in 1/min).
Never type a number in a text: calculate it and use show. If the figure is refused, read the error, correct the commands and send them all again.
