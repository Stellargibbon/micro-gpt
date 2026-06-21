# Knob Sweep — between-Siege-round cheat sheet

Each run = 4000 fixed steps, fixed seed. ~95 seconds. Fits one between-round gap.
Only the named knob changes; everything else is held constant. Honest A/B.

Run order (fire one when a match ends, check the line when the next ends):

  STEP 0 — baseline (the reference line, run this FIRST)
    m run sweep.py --baseline

  d_model (capacity):
    m run sweep.py --knob d_model --value 64
    m run sweep.py --knob d_model --value 256
    # (128 = baseline, already done in step 0)

  block (context length):
    m run sweep.py --knob block --value 64
    m run sweep.py --knob block --value 256

  batch (gradient stability / speed):
    m run sweep.py --knob batch --value 64
    m run sweep.py --knob batch --value 256

7 runs total (~11 min GPU, spread across rounds). Results pile up in
logs/sweep.csv — one line each: knob, value, final_loss, tokens/sec, wall_s.

See the table any time:
    column -s, -t logs/sweep.csv

WATCH FOR:
- d_model up   -> lower loss? (capacity). but watch tok/s drop (slower).
- block up     -> lower loss? (more context). tok/s drops harder (O(T^2)).
- batch up     -> tok/s up (better GPU use), but loss may be HIGHER
                  (fewer updates in 4000 steps). this is the speed/quality trade.
- anything that DIVERGES (loss climbing / NaN) -> that knob's too aggressive.

NOTE: don't fire a run while a match is live — it shares the GPU. Run it in the
gap between rounds, let it finish, then queue your next match.

When all 7 are logged, tell me and I'll turn sweep.csv into the real results
table for the README (replacing the "untested intuitions" section).
