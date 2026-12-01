# LunarGuard-RL
Custom 8x8 lunar rover Gymnasium game. Collect samples, avoid craters and return to base; press B to finish. Rocks block movement. Recharge at the yellow station. Maps are generated with a feasible safe route. This is a simplified simulation, not real lunar physics.

Install dependencies: `python -m pip install -r requirements.txt` (retain an existing compatible CUDA PyTorch installation).

Commands:
- `python lunar_guard.py check`
- `python lunar_guard.py play`
- `python lunar_guard.py train --steps 5000 --out smoke_test`
- `python lunar_guard.py train --steps 100000 --out results`
- `python lunar_guard.py evaluate --out results`
- `python lunar_guard.py play --agent dqn --mode shaped --out results`
- `python lunar_guard.py evaluate --out results --difficulty hard`

Training uses both reward designs and seeds 42, 123, 999. Evaluation uses matched held-out map seeds and a common sparse reward. Action masks exclude blocked moves and unavailable interactions but not craters. The heuristic uses shortest safe paths and full map knowledge, as does the agent's observation. Hard evaluation retains input dimensions. Results include seed-level summary, outcome counts, learning curves and failure traces. No results are precomputed. Use the failure traces to diagnose at least two observed failures, and report limitations. A smoke test is not evidence of convergence.
