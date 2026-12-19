"""End-of-sample repetition loops (protocol gate.loop_rule): a completion ends in a loop when its last 3*p tokens are one
span of p >= MIN_SPAN tokens repeated REPEATS = 3 times in a row.

On the reversed token list r, a period-p repeat of length k*p at the end of the completion means r[0:(k-1)*p] equals
r[p:k*p], that is, the Z-function value z[p] >= (k-1)*p. One Z-function pass (linear time) checks every p at once.
"""
MIN_SPAN = 50
REPEATS = 3


def z_function(s):
  n = len(s)
  z = [0] * n
  if n:
    z[0] = n
  left = right = 0
  for i in range(1, n):
    if i < right:
      z[i] = min(right - i, z[i - left])
    while i + z[i] < n and s[z[i]] == s[i + z[i]]:
      z[i] += 1
    if i + z[i] > right:
      left, right = i, i + z[i]
  return z


def end_loop(token_ids, min_span=MIN_SPAN, repeats=REPEATS):
  """The smallest period p >= min_span such that the completion ends with `repeats` copies of a p-token span, or None."""
  r = list(reversed(token_ids))
  n = len(r)
  if n < min_span * repeats:
    return None
  z = z_function(r)
  for p in range(min_span, n // repeats + 1):
    if z[p] >= (repeats - 1) * p:
      return p
  return None
