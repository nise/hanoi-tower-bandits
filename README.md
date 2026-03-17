# Demostrating contextual bandits for scaffolds in the tower of Hanoi

A browser-based demo exploring how reinforcement learning can guide adaptive scaffolding in an educational game. A Tower of Hanoi puzzle serves as the task environment, and an RL agent selects scaffold interventions (hints, reminders, Socratic probes) in real time. An optional Ollama/phi3 connection generates natural language; without it, built-in fallback responses are used.

Two agent modes are available via a UI dropdown: a Thompson Sampling contextual bandit (default, sample-efficient) and a PPO deep RL agent (for simulation/research).

See the demo: https://nise.github.io/hanoi-tower-bandits/

## Open concerns

- **Reward design:** Compliance is the primary signal but easy to game. Denser intermediate signals would help.
- **Online learning ethics:** Early policy decisions affect real learners. The bandit mitigates this with a heuristic warm-start, but offline pre-training on logged data would be safer for production.

## State representations

### Bandit mode: 8 context buckets

| Bucket | Progress | Risk | Description                       |
| ------ | -------- | ---- | --------------------------------- |
| 0      | 0%       | Low  | Start of game, compliant user     |
| 1      | 25%      | Low  | Early progress, compliant         |
| 2      | 50%      | Low  | Mid-game, compliant               |
| 3      | 75%+     | Low  | Near completion, compliant        |
| 4      | 0%       | High | Start of game, many violations    |
| 5      | 25%      | High | Early progress, struggling        |
| 6      | 50%      | High | Mid-game, struggling              |
| 7      | 75%+     | High | Near completion, still struggling |

Risk is high when `complianceRate < 0.5`.

### PPO mode: 16-dimensional vector

| Index | Feature                | Range | Description                            |
| ----- | ---------------------- | ----- | -------------------------------------- |
| 0     | moveCount              | [0,1] | Normalized move count (÷20)            |
| 1     | violations             | [0,1] | Normalized violation count (÷10)       |
| 2     | complianceRate         | [0,1] | Rolling scaffold adherence             |
| 3     | progress               | [0,1] | Disks on target tower / total          |
| 4     | efficiency             | [0,1] | optimal_moves / actual_moves           |
| 5     | timeSinceStart         | [0,1] | Elapsed time (capped at 2 min)         |
| 6-11  | towerEncodings         | [0,1] | 2 features per tower (depth, top disk) |
| 12    | turnsSinceIntervention | [0,∞) | Dialogue turns since last scaffold     |
| 13    | lastActionType         | [0,6] | Previous scaffold action               |
| 14    | userAskedForHelp       | {0,1} | Binary help request flag               |
| 15    | recentViolations       | [0,∞) | Violations in last 5 moves             |

## Actions

7 discrete scaffold strategies: no intervention, soft reminder, explicit instruction, contextual example, motivational prompt, inquiry probe, constraint enforcement.

## Reward

```
r_t = compliance(t) + 0.2·progress(t) - 0.1·action_intensity + 5.0·completion_bonus
```

Violations give -1.0, valid moves give +1.0 × compliance rate, episode completion gives +5.0 scaled by move efficiency.

## Running

```bash
python3 -m http.server 8080
# open http://localhost:8080
```

For LLM scaffold messages, install [Ollama](https://ollama.ai) and `ollama pull phi3:latest`. Without it, the system uses built-in fallback responses.

## License

MIT
