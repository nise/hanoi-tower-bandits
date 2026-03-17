/**
 * RL Scaffold Demo — Adaptive Learning System
 *
 * Architecture:
 * - MDP: State = (game_state, user_behavior, dialogue_context)
 * - Actions: Discrete scaffold intervention strategies (0-6)
 * - Reward: Scaffold compliance + task performance - intervention cost
 * - Policy: Small MLP trained with PPO-style updates
 * - LLM: Ollama phi3:latest for natural language generation
 */

// ============================================================================
// CONFIGURATION
// ============================================================================

const CONFIG = {
  ollama: {
    endpoint: "http://localhost:11434",
    model: "phi3:latest",
  },
  // Agent mode: 'bandit' (Thompson Sampling, sample-efficient) or 'ppo' (deep RL, needs many episodes)
  agentMode: "bandit",
  rl: {
    stateDim: 16, // State vector dimensionality
    numActions: 7, // Discrete scaffold strategies
    gamma: 0.99, // Discount factor
    lambda: 0.95, // GAE lambda
    clipEpsilon: 0.2, // PPO clip parameter
    learningRate: 0.001,
    entropyCoeff: 0.01, // Entropy bonus for exploration
    batchSize: 32,
    epochs: 4, // PPO epochs per update
  },
  bandit: {
    numContextBuckets: 8, // Discretized context states
    numActions: 7,
    priorAlpha: 1, // Beta distribution prior (uniform)
    priorBeta: 1,
  },
  game: {
    numDisks: 3,
    optimalMoves: 7, // 2^n - 1
  },
};

// Scaffold action labels
const SCAFFOLD_ACTIONS = {
  0: "no_intervention",
  1: "soft_reminder",
  2: "explicit_instruction",
  3: "contextual_example",
  4: "motivational_prompt",
  5: "inquiry_probe",
  6: "constraint_enforcement",
};

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

function timestamp() {
  const now = new Date();
  return now.toTimeString().split(" ")[0];
}

function logActivity(action, type = "") {
  const log = document.getElementById("activityLog");
  const entry = document.createElement("div");
  entry.className = "log-entry";
  entry.innerHTML = `
    <span class="log-time">${timestamp()}</span>
    <span class="log-action ${type}">${action}</span>
  `;
  log.appendChild(entry);
  log.scrollTop = log.scrollHeight;
}

function updateMetric(id, value) {
  document.getElementById(id).textContent = value;
}

function updateChart(chartId, values, maxBars = 15) {
  const chart = document.getElementById(chartId);
  chart.innerHTML = "";
  const recent = values.slice(-maxBars);
  const max = Math.max(...recent, 1);
  recent.forEach((v) => {
    const bar = document.createElement("div");
    bar.className = "chart-bar";
    bar.style.height = `${(v / max) * 40}px`;
    chart.appendChild(bar);
  });
}

// ============================================================================
// TOWER OF HANOI GAME
// ============================================================================

class HanoiGame {
  constructor(numDisks = 3) {
    this.numDisks = numDisks;
    this.towers = [[], [], []];
    this.moveHistory = [];
    this.selectedTower = null;
    this.moveCount = 0;
    this.violations = 0;
    this.scaffoldCompliance = [];
    this.lastScaffoldAction = null;
    this.startTime = Date.now();

    this.initGame();
    this.render();
    this.bindEvents();
  }

  initGame() {
    // Initialize with all disks on tower 0
    this.towers = [[], [], []];
    for (let i = this.numDisks; i >= 1; i--) {
      this.towers[0].push(i);
    }
    this.moveHistory = [];
    this.moveCount = 0;
    this.violations = 0;
    this.scaffoldCompliance = [];
    this.selectedTower = null;
    this.startTime = Date.now();

    updateMetric("moveCount", 0);
    updateMetric("optimalMoves", Math.pow(2, this.numDisks) - 1);
    updateMetric("complianceRate", "—");
  }

  render() {
    for (let i = 0; i < 3; i++) {
      const towerEl = document.getElementById(`tower${i}`);
      // Remove existing disks
      towerEl.querySelectorAll(".disk").forEach((d) => d.remove());

      // Add disks
      this.towers[i].forEach((diskSize) => {
        const disk = document.createElement("div");
        disk.className = "disk";
        disk.dataset.size = diskSize;
        towerEl.appendChild(disk);
      });

      // Update selection state
      towerEl.classList.toggle("selected", this.selectedTower === i);
    }
  }

  bindEvents() {
    document.querySelectorAll(".tower").forEach((tower) => {
      tower.addEventListener("click", (e) => {
        const towerIndex = parseInt(tower.dataset.tower);
        this.handleTowerClick(towerIndex);
      });
    });
  }

  handleTowerClick(towerIndex) {
    if (this.selectedTower === null) {
      // Select source tower
      if (this.towers[towerIndex].length > 0) {
        this.selectedTower = towerIndex;
        logActivity(`Selected tower ${["A", "B", "C"][towerIndex]}`);
      }
    } else {
      // Attempt move
      const success = this.moveDisk(this.selectedTower, towerIndex);
      this.selectedTower = null;

      if (success && this.isComplete()) {
        this.onGameComplete();
      }
    }
    this.render();
  }

  moveDisk(from, to) {
    if (from === to) {
      this.selectedTower = null;
      return false;
    }

    const fromTower = this.towers[from];
    const toTower = this.towers[to];

    if (fromTower.length === 0) {
      logActivity("Invalid: Empty source tower", "violation");
      return false;
    }

    const disk = fromTower[fromTower.length - 1];
    const topDisk = toTower.length > 0 ? toTower[toTower.length - 1] : Infinity;

    if (disk > topDisk) {
      // VIOLATION: Larger disk on smaller
      this.violations++;
      logActivity(
        `VIOLATION: Cannot place disk ${disk} on disk ${topDisk}`,
        "violation",
      );

      // Record scaffold non-compliance
      this.scaffoldCompliance.push(0);

      // Trigger RL agent response
      window.rlAgent?.onViolation(this.getState());

      return false;
    }

    // Valid move
    fromTower.pop();
    toTower.push(disk);
    this.moveCount++;
    this.moveHistory.push({ from, to, disk });

    // Record scaffold compliance (followed the rules)
    this.scaffoldCompliance.push(1);

    updateMetric("moveCount", this.moveCount);
    logActivity(
      `Moved disk ${disk}: ${["A", "B", "C"][from]} → ${["A", "B", "C"][to]}`,
      "success",
    );

    // Notify RL agent of valid move
    window.rlAgent?.onValidMove(this.getState());

    // Update compliance rate
    const rate = this.getComplianceRate();
    updateMetric("complianceRate", `${Math.round(rate * 100)}%`);

    return true;
  }

  undo() {
    if (this.moveHistory.length === 0) return;

    const lastMove = this.moveHistory.pop();
    this.towers[lastMove.to].pop();
    this.towers[lastMove.from].push(lastMove.disk);
    this.moveCount--;

    updateMetric("moveCount", this.moveCount);
    logActivity("Undo performed");
    this.render();
  }

  isComplete() {
    return this.towers[2].length === this.numDisks;
  }

  onGameComplete() {
    const elapsed = ((Date.now() - this.startTime) / 1000).toFixed(1);
    const optimal = Math.pow(2, this.numDisks) - 1;
    const efficiency = ((optimal / this.moveCount) * 100).toFixed(1);

    logActivity(
      `🎉 PUZZLE SOLVED in ${this.moveCount} moves (${efficiency}% efficiency)`,
      "success",
    );

    window.rlAgent?.onEpisodeComplete({
      moves: this.moveCount,
      optimal,
      violations: this.violations,
      complianceRate: this.getComplianceRate(),
      elapsed,
    });
  }

  getComplianceRate() {
    if (this.scaffoldCompliance.length === 0) return 0;
    return (
      this.scaffoldCompliance.reduce((a, b) => a + b, 0) /
      this.scaffoldCompliance.length
    );
  }

  getState() {
    // Encode game state as feature vector for RL
    return {
      towers: this.towers.map((t) => [...t]),
      moveCount: this.moveCount,
      violations: this.violations,
      complianceRate: this.getComplianceRate(),
      progress: this.towers[2].length / this.numDisks,
      efficiency:
        this.moveCount > 0
          ? (Math.pow(2, this.numDisks) - 1) / this.moveCount
          : 1,
      timeSinceStart: (Date.now() - this.startTime) / 1000,
    };
  }

  reset() {
    this.initGame();
    this.render();
    logActivity("Game reset");
  }

  // Get optimal next move (for scaffolding)
  getOptimalHint() {
    // Simplified hint logic for Tower of Hanoi
    const state = this.towers;

    // Find the smallest disk that can make progress
    for (let size = 1; size <= this.numDisks; size++) {
      for (let t = 0; t < 3; t++) {
        const tower = state[t];
        if (tower.length > 0 && tower[tower.length - 1] === size) {
          // Found disk, suggest optimal target
          const targets = [0, 1, 2].filter((x) => x !== t);
          for (const target of targets) {
            const targetTop =
              state[target].length > 0
                ? state[target][state[target].length - 1]
                : Infinity;
            if (size < targetTop) {
              return {
                from: ["A", "B", "C"][t],
                to: ["A", "B", "C"][target],
                disk: size,
              };
            }
          }
        }
      }
    }
    return null;
  }
}

// ============================================================================
// HEURISTIC EXPERT POLICY (warm-start prior)
// ============================================================================

function heuristicPolicy(gameState) {
  // Expert-designed rules for scaffold selection
  // Returns action index based on game state
  const { violations, complianceRate, progress, moveCount } = gameState;

  // High violations → constraint enforcement (action 6)
  if (violations > 3) return 6;

  // Just violated → explicit instruction (action 2)
  if (violations > 0 && complianceRate < 0.5) return 2;

  // Early game, no violations → soft reminder (action 1)
  if (moveCount < 3 && violations === 0) return 1;

  // Stuck (many moves, low progress) → inquiry probe (action 5)
  if (moveCount > 10 && progress < 0.3) return 5;

  // Making progress → motivational (action 4)
  if (progress > 0.5 && complianceRate > 0.7) return 4;

  // Moderate state → contextual example (action 3)
  if (complianceRate < 0.7) return 3;

  // Default: no intervention (action 0)
  return 0;
}

// ============================================================================
// THOMPSON SAMPLING CONTEXTUAL BANDIT (sample-efficient)
// ============================================================================

class ThompsonBanditAgent {
  constructor() {
    const { numContextBuckets, numActions, priorAlpha, priorBeta } =
      CONFIG.bandit;

    // Beta distribution parameters for each (context, action) pair
    // alpha[c][a] = successes + prior, beta[c][a] = failures + prior
    this.alpha = [];
    this.beta = [];
    for (let c = 0; c < numContextBuckets; c++) {
      this.alpha[c] = new Array(numActions).fill(priorAlpha);
      this.beta[c] = new Array(numActions).fill(priorBeta);
    }

    // Warm-start from heuristic: inject pseudo-observations
    this.warmStartFromHeuristic();

    // Metrics
    this.episodeCount = 0;
    this.totalReward = 0;
    this.rewardHistory = [];
    this.successHistory = [];
    this.interactionCount = 0;

    // State tracking
    this.lastContext = null;
    this.lastAction = null;

    logActivity("Thompson Sampling bandit initialized (sample-efficient mode)");
  }

  warmStartFromHeuristic() {
    // Inject pseudo-observations from heuristic expert
    // This gives the bandit a reasonable starting policy
    const pseudoCount = 5; // Strength of prior belief
    const { numContextBuckets, numActions } = CONFIG.bandit;

    for (let c = 0; c < numContextBuckets; c++) {
      // Simulate what the heuristic would recommend in this context
      const fakeState = this.contextBucketToState(c);
      const expertAction = heuristicPolicy(fakeState);

      // Boost the expert's preferred action
      this.alpha[c][expertAction] += pseudoCount;

      // Slightly penalize high-cost actions in all buckets
      for (let a = 0; a < numActions; a++) {
        if (a >= 5) this.beta[c][a] += 2; // Penalize heavy interventions
      }
    }

    logActivity("Bandit warm-started from heuristic prior");
  }

  contextBucketToState(bucket) {
    // Map context bucket back to approximate game state for heuristic
    const { numContextBuckets } = CONFIG.bandit;
    const progress = (bucket % 4) / 3;
    const highViolation = bucket >= 4;
    return {
      moveCount: Math.floor(progress * 15),
      violations: highViolation ? 4 : 0,
      complianceRate: highViolation ? 0.3 : 0.8,
      progress,
      efficiency: 0.7,
      timeSinceStart: progress * 60,
    };
  }

  discretizeContext(gameState) {
    // Map continuous state to discrete context bucket
    // 2 dimensions × 4 levels = 8 buckets (compact for small data)
    const progressBucket = Math.min(3, Math.floor(gameState.progress * 4));
    const riskBucket = gameState.complianceRate < 0.5 ? 1 : 0;
    return riskBucket * 4 + progressBucket;
  }

  sampleBeta(alpha, beta) {
    // Sample from Beta(alpha, beta) using Jöhnk's algorithm
    // Simplified: use gamma approximation
    const x = this.sampleGamma(alpha);
    const y = this.sampleGamma(beta);
    return x / (x + y);
  }

  sampleGamma(shape) {
    // Marsaglia and Tsang's method for Gamma(shape, 1)
    if (shape < 1) {
      return this.sampleGamma(shape + 1) * Math.pow(Math.random(), 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    while (true) {
      let x, v;
      do {
        x = this.randn();
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = Math.random();
      if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  randn() {
    // Box-Muller transform for standard normal
    const u1 = Math.random();
    const u2 = Math.random();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  selectAction(gameState) {
    const context = this.discretizeContext(gameState);
    const { numActions } = CONFIG.bandit;

    // Thompson Sampling: sample from each arm's posterior, pick the max
    let bestAction = 0;
    let bestSample = -Infinity;

    const samples = [];
    for (let a = 0; a < numActions; a++) {
      const sample = this.sampleBeta(
        this.alpha[context][a],
        this.beta[context][a],
      );
      samples.push(sample);
      if (sample > bestSample) {
        bestSample = sample;
        bestAction = a;
      }
    }

    this.lastContext = context;
    this.lastAction = bestAction;
    this.interactionCount++;

    return {
      action: bestAction,
      actionName: SCAFFOLD_ACTIONS[bestAction],
      probs: samples, // posterior samples (for display)
    };
  }

  update(context, action, reward) {
    // Convert continuous reward to binary outcome for Beta update
    const success = reward > 0 ? 1 : 0;

    if (success) {
      this.alpha[context][action] += 1;
    } else {
      this.beta[context][action] += 1;
    }
  }

  async onValidMove(gameState) {
    const result = this.selectAction(gameState);
    const reward = this.computeReward(gameState, result.action, "valid_move");

    this.update(this.lastContext, result.action, reward);
    this.totalReward += reward;
    updateMetric("totalReward", this.totalReward.toFixed(2));
    updateMetric("trajectoryCount", this.interactionCount);

    if (result.action > 0 && Math.random() < 0.3) {
      this.triggerScaffold(result.actionName, gameState);
    }
  }

  async onViolation(gameState) {
    const result = this.selectAction(gameState);
    const reward = this.computeReward(gameState, result.action, "violation");

    this.update(this.lastContext, result.action, reward);
    this.totalReward += reward;
    updateMetric("totalReward", this.totalReward.toFixed(2));
    updateMetric("trajectoryCount", this.interactionCount);

    this.triggerScaffold(result.actionName, gameState);
  }

  async onEpisodeComplete(stats) {
    this.episodeCount++;
    updateMetric("episodeCount", this.episodeCount);

    const reward = this.computeReward(stats, 0, "episode_complete");
    this.totalReward += reward;
    this.rewardHistory.push(reward);
    this.successHistory.push(stats.complianceRate);

    updateMetric(
      "scaffoldSuccess",
      `${Math.round(stats.complianceRate * 100)}%`,
    );
    updateChart("rewardChart", this.rewardHistory);
    updateChart(
      "successChart",
      this.successHistory.map((s) => s * 100),
    );

    // Update dashboard
    const avgReturn =
      this.rewardHistory.length > 0
        ? this.rewardHistory.slice(-10).reduce((a, b) => a + b, 0) /
          Math.min(this.rewardHistory.length, 10)
        : 0;
    updateMetric("avgReturn", avgReturn.toFixed(2));

    // Show posterior concentration as "entropy" (lower = more certain)
    const entropy = this.computePosteriorEntropy();
    updateMetric("entropy", entropy.toFixed(3));
    updateMetric("policyLoss", "—");
    updateMetric("epochNum", this.interactionCount);
    document.getElementById("trainingProgress").style.width =
      `${Math.min(100, (this.interactionCount / 100) * 100)}%`;
  }

  computeReward(gameState, action, event) {
    let reward = 0;
    if (event === "valid_move") {
      reward += 1.0 * (gameState.complianceRate || 0);
    } else if (event === "violation") {
      reward -= 1.0;
    } else if (event === "episode_complete") {
      const efficiency =
        (Math.pow(2, CONFIG.game.numDisks) - 1) / (gameState.moves || 1);
      reward += 5.0 * efficiency;
    }
    if (action > 0) reward -= 0.1 * action;
    reward += 0.2 * (gameState.progress || 0);
    return reward;
  }

  computePosteriorEntropy() {
    // Average entropy of posterior Beta distributions across contexts
    const { numContextBuckets, numActions } = CONFIG.bandit;
    let totalEntropy = 0;
    let count = 0;
    for (let c = 0; c < numContextBuckets; c++) {
      for (let a = 0; a < numActions; a++) {
        const al = this.alpha[c][a];
        const be = this.beta[c][a];
        const total = al + be;
        // Beta distribution entropy approximation
        const variance = (al * be) / (total * total * (total + 1));
        totalEntropy += variance;
        count++;
      }
    }
    return totalEntropy / count;
  }

  async triggerScaffold(actionType, gameState) {
    const message = await generateScaffoldMessage(actionType, gameState);
    if (message) {
      addChatMessage(message, "scaffold");
    }
  }

  // Serialization for persistence
  exportPolicy() {
    return {
      alpha: this.alpha,
      beta: this.beta,
      interactions: this.interactionCount,
    };
  }

  importPolicy(data) {
    if (data.alpha) this.alpha = data.alpha;
    if (data.beta) this.beta = data.beta;
    if (data.interactions) this.interactionCount = data.interactions;
    logActivity(
      `Imported bandit policy (${data.interactions} prior interactions)`,
    );
  }
}

// ============================================================================
// RL AGENT — PPO (TensorFlow.js) [for simulation / research]
// ============================================================================

class RLAgent {
  constructor() {
    this.policyNet = null;
    this.valueNet = null;
    this.optimizer = null;

    // Experience buffer
    this.trajectories = [];
    this.currentTrajectory = [];

    // Metrics
    this.episodeCount = 0;
    this.totalReward = 0;
    this.rewardHistory = [];
    this.lossHistory = [];
    this.successHistory = [];

    // State tracking
    this.lastState = null;
    this.lastAction = null;

    this.initNetworks();
  }

  async initNetworks() {
    // Policy network: state -> action probabilities
    this.policyNet = tf.sequential({
      layers: [
        tf.layers.dense({
          inputShape: [CONFIG.rl.stateDim],
          units: 64,
          activation: "relu",
        }),
        tf.layers.dense({ units: 64, activation: "relu" }),
        tf.layers.dense({ units: CONFIG.rl.numActions, activation: "softmax" }),
      ],
    });

    // Value network: state -> expected return
    this.valueNet = tf.sequential({
      layers: [
        tf.layers.dense({
          inputShape: [CONFIG.rl.stateDim],
          units: 64,
          activation: "relu",
        }),
        tf.layers.dense({ units: 64, activation: "relu" }),
        tf.layers.dense({ units: 1 }),
      ],
    });

    this.optimizer = tf.train.adam(CONFIG.rl.learningRate);

    logActivity("RL networks initialized (TensorFlow.js)");
    console.log("Policy network:", this.policyNet.summary());
  }

  encodeState(gameState, dialogueContext = {}) {
    // Encode game state + user behavior into fixed-size vector
    const features = [
      // Game state (6 features)
      gameState.moveCount / 20, // Normalized move count
      gameState.violations / 10, // Normalized violations
      gameState.complianceRate, // Compliance rate [0,1]
      gameState.progress, // Progress towards goal [0,1]
      gameState.efficiency, // Move efficiency
      Math.min(gameState.timeSinceStart / 120, 1), // Time (capped at 2 min)

      // Tower encodings (6 features: 2 per tower)
      gameState.towers[0]?.length / CONFIG.game.numDisks || 0,
      gameState.towers[0]?.[gameState.towers[0].length - 1] /
        CONFIG.game.numDisks || 0,
      gameState.towers[1]?.length / CONFIG.game.numDisks || 0,
      gameState.towers[1]?.[gameState.towers[1].length - 1] /
        CONFIG.game.numDisks || 0,
      gameState.towers[2]?.length / CONFIG.game.numDisks || 0,
      gameState.towers[2]?.[gameState.towers[2].length - 1] /
        CONFIG.game.numDisks || 0,

      // Dialogue/intervention context (4 features)
      dialogueContext.turnsSinceIntervention || 0,
      dialogueContext.lastActionType || 0,
      dialogueContext.userAskedForHelp ? 1 : 0,
      dialogueContext.recentViolations || 0,
    ];

    return features;
  }

  async selectAction(gameState, dialogueContext = {}) {
    const stateVector = this.encodeState(gameState, dialogueContext);

    return tf.tidy(() => {
      const stateTensor = tf.tensor2d([stateVector]);
      const probs = this.policyNet.predict(stateTensor);
      const probsArray = probs.dataSync();

      // Sample from categorical distribution
      const action = tf.multinomial(probs, 1).dataSync()[0];
      const logProb = Math.log(probsArray[action] + 1e-8);

      // Store for training
      this.lastState = stateVector;
      this.lastAction = action;

      return {
        action,
        actionName: SCAFFOLD_ACTIONS[action],
        logProb,
        probs: Array.from(probsArray),
      };
    });
  }

  computeReward(gameState, action, event) {
    let reward = 0;

    // Compliance reward (primary signal)
    if (event === "valid_move") {
      reward += 1.0 * gameState.complianceRate;
    } else if (event === "violation") {
      reward -= 1.0;
    } else if (event === "episode_complete") {
      // Bonus for completion
      const efficiency =
        (Math.pow(2, CONFIG.game.numDisks) - 1) / gameState.moves;
      reward += 5.0 * efficiency;
    }

    // Intervention cost (penalize over-scaffolding)
    if (action > 0) {
      reward -= 0.1 * action; // Higher-intensity actions cost more
    }

    // Progress bonus
    reward += 0.2 * gameState.progress;

    return reward;
  }

  async onValidMove(gameState) {
    const action = await this.selectAction(gameState);
    const reward = this.computeReward(gameState, action.action, "valid_move");

    this.currentTrajectory.push({
      state: this.lastState,
      action: action.action,
      reward,
      logProb: action.logProb,
    });

    this.totalReward += reward;
    updateMetric("totalReward", this.totalReward.toFixed(2));

    // Decide whether to intervene
    if (action.action > 0 && Math.random() < 0.3) {
      // Probabilistic intervention to avoid spam
      this.triggerScaffold(action.actionName, gameState);
    }
  }

  async onViolation(gameState) {
    const action = await this.selectAction(gameState);
    const reward = this.computeReward(gameState, action.action, "violation");

    this.currentTrajectory.push({
      state: this.lastState,
      action: action.action,
      reward,
      logProb: action.logProb,
    });

    this.totalReward += reward;
    updateMetric("totalReward", this.totalReward.toFixed(2));

    // Always intervene on violations
    this.triggerScaffold(action.actionName, gameState);
  }

  async onEpisodeComplete(stats) {
    this.episodeCount++;
    updateMetric("episodeCount", this.episodeCount);

    const reward = this.computeReward(stats, 0, "episode_complete");
    this.totalReward += reward;
    this.rewardHistory.push(reward);
    this.successHistory.push(stats.complianceRate);

    // Store trajectory
    if (this.currentTrajectory.length > 0) {
      this.trajectories.push([...this.currentTrajectory]);
      this.currentTrajectory = [];
    }

    updateMetric("trajectoryCount", this.trajectories.flat().length);
    updateMetric(
      "scaffoldSuccess",
      `${Math.round(stats.complianceRate * 100)}%`,
    );

    updateChart("rewardChart", this.rewardHistory);
    updateChart(
      "successChart",
      this.successHistory.map((s) => s * 100),
    );

    // Train if enough data
    if (this.trajectories.length >= 5) {
      await this.train();
    }
  }

  async train() {
    const allExperiences = this.trajectories.flat();
    if (allExperiences.length < CONFIG.rl.batchSize) return;

    logActivity(`Training on ${allExperiences.length} experiences...`);

    for (let epoch = 0; epoch < CONFIG.rl.epochs; epoch++) {
      // Shuffle and batch
      tf.util.shuffle(allExperiences);

      const loss = await this.ppoUpdate(
        allExperiences.slice(0, CONFIG.rl.batchSize),
      );
      this.lossHistory.push(loss);

      updateMetric("policyLoss", loss.toFixed(4));
      updateMetric("epochNum", epoch + 1);
      document.getElementById("trainingProgress").style.width =
        `${((epoch + 1) / CONFIG.rl.epochs) * 100}%`;
    }

    updateChart("lossChart", this.lossHistory);

    // Compute average return
    const avgReturn =
      this.rewardHistory.length > 0
        ? this.rewardHistory.slice(-10).reduce((a, b) => a + b, 0) /
          Math.min(this.rewardHistory.length, 10)
        : 0;
    updateMetric("avgReturn", avgReturn.toFixed(2));

    // Compute entropy
    const entropy = await this.computeEntropy();
    updateMetric("entropy", entropy.toFixed(3));

    logActivity("Training epoch complete");
  }

  async ppoUpdate(batch) {
    return tf.tidy(() => {
      const states = tf.tensor2d(batch.map((e) => e.state));
      const actions = tf.tensor1d(
        batch.map((e) => e.action),
        "int32",
      );
      const oldLogProbs = tf.tensor1d(batch.map((e) => e.logProb));
      const rewards = tf.tensor1d(batch.map((e) => e.reward));

      // Compute advantages (simplified: reward - baseline)
      const values = this.valueNet.predict(states).squeeze();
      const advantages = rewards.sub(values);

      // PPO loss computation
      const { grads, value: loss } = tf.variableGrads(() => {
        const newProbs = this.policyNet.predict(states);
        const newLogProbs = tf.log(
          tf.gather(newProbs, actions, 1).squeeze().add(1e-8),
        );

        // Probability ratio
        const ratio = tf.exp(newLogProbs.sub(oldLogProbs));

        // Clipped objective
        const clippedRatio = tf.clipByValue(
          ratio,
          1 - CONFIG.rl.clipEpsilon,
          1 + CONFIG.rl.clipEpsilon,
        );
        const surr1 = ratio.mul(advantages);
        const surr2 = clippedRatio.mul(advantages);
        const policyLoss = tf.minimum(surr1, surr2).mean().neg();

        // Value loss
        const valueLoss = tf.losses.meanSquaredError(rewards, values).mul(0.5);

        // Entropy bonus
        const entropy = newProbs
          .mul(tf.log(newProbs.add(1e-8)))
          .sum(1)
          .mean()
          .neg();

        return policyLoss
          .add(valueLoss)
          .sub(entropy.mul(CONFIG.rl.entropyCoeff));
      });

      // Apply gradients
      this.optimizer.applyGradients(grads);

      return loss.dataSync()[0];
    });
  }

  async computeEntropy() {
    // Sample random state to estimate policy entropy
    const randomState = Array(CONFIG.rl.stateDim)
      .fill(0)
      .map(() => Math.random());

    return tf.tidy(() => {
      const probs = this.policyNet.predict(tf.tensor2d([randomState]));
      const entropy = probs
        .mul(tf.log(probs.add(1e-8)))
        .sum()
        .neg();
      return entropy.dataSync()[0];
    });
  }

  async triggerScaffold(actionType, gameState) {
    const message = await generateScaffoldMessage(actionType, gameState);
    if (message) {
      addChatMessage(message, "scaffold");
    }
  }
}

// ============================================================================
// OLLAMA / LLM INTEGRATION
// ============================================================================

let ollamaConnected = false;

async function checkOllamaConnection() {
  try {
    const response = await fetch(`${CONFIG.ollama.endpoint}/api/tags`, {
      method: "GET",
    });

    if (response.ok) {
      ollamaConnected = true;
      document.getElementById("ollamaStatus").classList.remove("error");
      document.getElementById("ollamaStatusText").textContent =
        "Ollama: Connected";
      logActivity("Ollama connected successfully");
      return true;
    }
  } catch (error) {
    console.error("Ollama connection failed:", error);
  }

  ollamaConnected = false;
  document.getElementById("ollamaStatus").classList.add("error");
  document.getElementById("ollamaStatusText").textContent =
    "Ollama: Offline (using fallback)";
  logActivity("Ollama offline — using built-in scaffold responses");
  return false;
}

async function queryOllama(prompt, systemPrompt = "") {
  if (!ollamaConnected) {
    return null;
  }

  try {
    const response = await fetch(`${CONFIG.ollama.endpoint}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: CONFIG.ollama.model,
        prompt: prompt,
        system: systemPrompt,
        stream: false,
        options: {
          temperature: 0.7,
          num_predict: 150,
        },
      }),
    });

    if (response.ok) {
      const data = await response.json();
      return data.response;
    }
  } catch (error) {
    console.error("Ollama query failed:", error);
  }

  return null;
}

async function generateScaffoldMessage(actionType, gameState) {
  const strategyPrompts = {
    no_intervention: null,
    soft_reminder: `Generate a brief, friendly reminder about Tower of Hanoi rules. The user has made ${gameState.moveCount} moves. Keep it under 30 words.`,
    explicit_instruction: `Give a clear, direct instruction for Tower of Hanoi. The user has ${gameState.violations} violations. State the rule they violated. Under 40 words.`,
    contextual_example: `Give a quick example of a valid Tower of Hanoi move. Current progress: ${Math.round(gameState.progress * 100)}%. Under 40 words.`,
    motivational_prompt: `Give brief encouragement for solving Tower of Hanoi. They've made ${gameState.moveCount} moves with ${Math.round(gameState.complianceRate * 100)}% compliance. Under 30 words.`,
    inquiry_probe: `Ask a Socratic question to help the user discover the Tower of Hanoi strategy. Under 25 words.`,
    constraint_enforcement: `Firmly remind the user of the Tower of Hanoi constraint: no larger disk on smaller disk. They've had ${gameState.violations} violations. Under 35 words.`,
  };

  const prompt = strategyPrompts[actionType];
  if (!prompt) return null;

  const systemPrompt = `You are a helpful puzzle tutor. Respond ONLY with the requested message, no preamble or meta-commentary. Be concise and supportive.`;

  // Try Ollama first
  let response = await queryOllama(prompt, systemPrompt);

  // Fallback responses if Ollama unavailable
  if (!response) {
    const fallbacks = {
      soft_reminder:
        "Remember: only one disk at a time, and smaller disks go on top of larger ones!",
      explicit_instruction:
        "Rule check: You cannot place a larger disk on a smaller one. Try a different target tower.",
      contextual_example:
        "Example: If disk 1 is on tower A and tower B is empty, moving disk 1 to B is always valid.",
      motivational_prompt:
        "You're making progress! Each valid move brings you closer to the solution.",
      inquiry_probe:
        "What's the smallest disk you could move right now? Where could it go?",
      constraint_enforcement:
        "Stop! The rules are absolute: larger disks cannot sit on smaller disks. Please choose a valid move.",
    };
    response = fallbacks[actionType] || "Keep trying!";
  }

  logActivity(`Scaffold triggered: ${actionType}`);
  return response;
}

async function handleUserMessage(message) {
  addChatMessage(message, "user");

  const gameState = window.game?.getState() || {};

  // Check for hint request
  if (
    message.toLowerCase().includes("hint") ||
    message.toLowerCase().includes("help")
  ) {
    const hint = window.game?.getOptimalHint();
    if (hint) {
      const hintMsg = `Try moving disk ${hint.disk} from tower ${hint.from} to tower ${hint.to}.`;
      addChatMessage(hintMsg, "agent");
      logActivity("User requested hint");
      return;
    }
  }

  // Query LLM for general response
  const systemPrompt = `You are a helpful Tower of Hanoi tutor. The user has made ${gameState.moveCount || 0} moves with ${gameState.violations || 0} violations. Answer concisely.`;

  let response = await queryOllama(message, systemPrompt);

  if (!response) {
    response =
      "I'm here to help you solve the puzzle! Try moving the smallest disk, or ask for a specific hint.";
  }

  addChatMessage(response, "agent");
}

function addChatMessage(text, type) {
  const container = document.getElementById("chatMessages");
  const msg = document.createElement("div");
  msg.className = `message ${type}`;
  msg.textContent = text;
  container.appendChild(msg);
  container.scrollTop = container.scrollHeight;
}

// ============================================================================
// SIMULATED TRAINING DATA GENERATOR
// ============================================================================

class TrainingDataGenerator {
  constructor(agent) {
    this.agent = agent;
  }

  generateSyntheticTrajectory() {
    // Simulate a user session with varying compliance
    const trajectory = [];
    const numSteps = 5 + Math.floor(Math.random() * 15);
    const baseComplianceRate = 0.3 + Math.random() * 0.6; // 30-90% compliance

    for (let t = 0; t < numSteps; t++) {
      const state = this.generateRandomState(t, numSteps, baseComplianceRate);
      const action = Math.floor(Math.random() * CONFIG.rl.numActions);
      const complied = Math.random() < baseComplianceRate;

      // Reward model
      let reward = complied ? 1.0 : -0.5;
      reward += (t / numSteps) * 0.3; // Progress bonus
      reward -= action * 0.05; // Intervention cost

      trajectory.push({
        state: this.agent.encodeState(state),
        action,
        reward,
        logProb: Math.log(1 / CONFIG.rl.numActions), // Uniform prior
      });
    }

    return trajectory;
  }

  generateRandomState(step, totalSteps, complianceRate) {
    return {
      towers: [
        [3 - Math.floor(step / 3)].filter((x) => x > 0),
        [Math.floor(step / 5)].filter((x) => x > 0 && x <= 3),
        [step % 3].filter((x) => x > 0 && x <= 3),
      ],
      moveCount: step * 2,
      violations: Math.floor((1 - complianceRate) * step),
      complianceRate: complianceRate,
      progress: step / totalSteps,
      efficiency: 0.5 + Math.random() * 0.5,
      timeSinceStart: step * 5,
    };
  }

  async generateAndTrain(numTrajectories = 20) {
    logActivity(`Generating ${numTrajectories} synthetic trajectories...`);

    for (let i = 0; i < numTrajectories; i++) {
      const trajectory = this.generateSyntheticTrajectory();
      this.agent.trajectories.push(trajectory);

      // Update UI
      updateMetric("trajectoryCount", this.agent.trajectories.flat().length);
      document.getElementById("trainingProgress").style.width =
        `${((i + 1) / numTrajectories) * 50}%`;

      // Small delay for visual feedback
      await new Promise((r) => setTimeout(r, 50));
    }

    // Train on synthetic data
    await this.agent.train();

    logActivity(
      `Pre-training complete with ${this.agent.trajectories.flat().length} experiences`,
    );
  }
}

// ============================================================================
// INITIALIZATION
// ============================================================================

let game, rlAgent, dataGenerator;

function createAgent(mode) {
  if (mode === "bandit") {
    return new ThompsonBanditAgent();
  } else {
    return new RLAgent();
  }
}

async function switchAgentMode(mode) {
  CONFIG.agentMode = mode;
  rlAgent = createAgent(mode);
  window.rlAgent = rlAgent;

  // Update UI
  const modeLabel =
    mode === "bandit" ? "Thompson Sampling Bandit" : "PPO (Deep RL)";
  document.getElementById("agentModeLabel").textContent = modeLabel;
  logActivity(`Switched to ${modeLabel} mode`);

  if (mode === "ppo") {
    dataGenerator = new TrainingDataGenerator(rlAgent);
    await dataGenerator.generateAndTrain(30);
  }
}

async function init() {
  // Initialize agent based on config
  rlAgent = createAgent(CONFIG.agentMode);
  window.rlAgent = rlAgent;

  // Initialize Game
  game = new HanoiGame(CONFIG.game.numDisks);
  window.game = game;

  // Initialize data generator (for PPO mode)
  if (CONFIG.agentMode === "ppo") {
    dataGenerator = new TrainingDataGenerator(rlAgent);
  }

  // Check Ollama connection
  await checkOllamaConnection();

  // Only pre-train if in PPO mode (bandit doesn't need it)
  if (CONFIG.agentMode === "ppo") {
    await dataGenerator.generateAndTrain(30);
  } else {
    logActivity("Bandit agent ready — no pre-training needed");
    document.getElementById("trainingProgress").style.width = "100%";
  }

  // Bind UI events
  document.getElementById("newGameBtn").addEventListener("click", () => {
    game.reset();
    addChatMessage(
      "New game started! Move all disks from tower A to tower C.",
      "agent",
    );
  });

  document.getElementById("hintBtn").addEventListener("click", () => {
    const hint = game.getOptimalHint();
    if (hint) {
      addChatMessage(
        `Hint: Try moving disk ${hint.disk} from ${hint.from} to ${hint.to}.`,
        "agent",
      );
      logActivity("Hint requested");
    } else {
      addChatMessage("The puzzle is already solved!", "agent");
    }
  });

  document.getElementById("undoBtn").addEventListener("click", () => {
    game.undo();
  });

  document.getElementById("sendBtn").addEventListener("click", () => {
    const input = document.getElementById("chatInput");
    const message = input.value.trim();
    if (message) {
      handleUserMessage(message);
      input.value = "";
    }
  });

  document.getElementById("chatInput").addEventListener("keypress", (e) => {
    if (e.key === "Enter") {
      document.getElementById("sendBtn").click();
    }
  });

  document.getElementById("rlModelName").textContent = CONFIG.ollama.model;

  // Agent mode selector
  const modeLabel =
    CONFIG.agentMode === "bandit"
      ? "Thompson Sampling Bandit"
      : "PPO (Deep RL)";
  document.getElementById("agentModeLabel").textContent = modeLabel;

  document
    .getElementById("agentModeSelect")
    .addEventListener("change", async (e) => {
      const mode = e.target.value;
      await switchAgentMode(mode);
    });

  logActivity("System fully initialized");
}

// Start
window.addEventListener("DOMContentLoaded", init);
