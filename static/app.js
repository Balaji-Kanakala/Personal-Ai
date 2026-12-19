const ARROWS = { UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→" };

let policy = {};        // best-known action per cell, e.g. {"0,0": "DOWN"}
let autoTimer = null;   // set while Auto Play is running

function setActivity(text) {
    document.getElementById("activity").textContent = text;
}

function refreshBoard(state) {

    const board = document.getElementById("board");

    board.innerHTML = "";
    board.style.gridTemplateColumns = `repeat(${state.size}, 1fr)`;

    state.board.forEach((row, x) => {

        row.forEach((cell, y) => {

            const element = document.createElement("div");

            element.className = "cell " + cell;

            if (cell === "agent") {
                element.textContent = "🤖";
            }
            else if (cell === "goal") {
                element.textContent = "🏁";
            }
            else if (cell === "obstacle") {
                element.textContent = "🧱";
            }
            else if (policy[`${x},${y}`]) {
                // What the agent currently thinks is the best move from here
                element.textContent = ARROWS[policy[`${x},${y}`]];
                element.classList.add("arrow");
            }

            board.appendChild(element);

        });

    });

    document.getElementById("position").textContent =
        `(${state.position[0]}, ${state.position[1]})`;

    document.getElementById("reward").textContent =
        state.reward;

    document.getElementById("moves").textContent =
        state.moves;

}

function refreshAgent(info) {

    policy = info.policy;

    document.getElementById("episode").textContent = info.episode;
    document.getElementById("epsilon").textContent = info.epsilon;

    const box = document.getElementById("qvalues");
    const values = info.q_values;
    const actions = Object.keys(values);

    box.innerHTML = "";

    if (actions.length === 0) {
        box.textContent = "The agent has not visited this cell yet.";
        return;
    }

    const best = Math.max(...Object.values(values));

    ["UP", "DOWN", "LEFT", "RIGHT"].forEach(action => {

        const element = document.createElement("div");
        element.className = "qvalue";

        if (values[action] === best && best !== 0) {
            element.classList.add("best");
        }

        const label = document.createElement("span");
        label.textContent = `${ARROWS[action]} ${action}`;

        const score = document.createElement("strong");
        score.textContent = values[action].toFixed(2);

        element.append(label, score);
        box.appendChild(element);

    });

}

async function post(url, body) {

    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {})
    });

    return { ok: response.ok, result: await response.json() };

}

async function loadAgent() {
    const response = await fetch("/api/agent");
    refreshAgent(await response.json());
}

// ---------- You control the agent ----------

async function move(action) {

    const { ok, result } = await post("/api/move", { action: action });

    if (!ok) {
        setActivity(result.error || "Something went wrong.");
        return;
    }

    await loadAgent();
    refreshBoard(result.state);

    const reward = result.last_reward;

    if (result.done) {
        setActivity("🎉 Agent reached the destination!");
    }
    else if (reward === -5) {
        setActivity("Obstacle detected! Reward: -5");
    }
    else if (reward === -2) {
        setActivity("Boundary reached! Reward: -2");
    }
    else {
        setActivity(`Moved ${action}. Reward: ${reward}`);
    }

}

async function resetGame() {

    const { result } = await post("/api/reset");

    await loadAgent();
    refreshBoard(result);

    setActivity("Agent restarted.");

}

// ---------- The agent controls itself ----------

async function agentStep() {

    const { result } = await post("/api/agent/step");

    refreshAgent(result.agent);
    refreshBoard(result.state);

    if (result.new_episode) {
        setActivity(`Episode ${result.agent.episode} started.`);
        return;
    }

    const cell = `(${result.from[0]}, ${result.from[1]})`;

    let text =
        `${cell} chose ${result.action} → reward ${result.last_reward}. ` +
        `Q changed ${result.old_q.toFixed(2)} → ${result.new_q.toFixed(2)}`;

    if (result.done) {
        text += ` 🎉 Goal reached in ${result.state.moves} moves, ` +
                `total reward ${result.state.reward}.`;
    }

    setActivity(text);

}

function toggleAuto() {

    const button = document.getElementById("auto");

    if (autoTimer !== null) {
        clearTimeout(autoTimer);
        autoTimer = null;
        button.textContent = "▶ Auto Play";
        return;
    }

    button.textContent = "⏸ Pause";

    const tick = async () => {
        await agentStep();

        if (autoTimer !== null) {
            const delay = Number(document.getElementById("speed").value);
            autoTimer = setTimeout(tick, delay);
        }
    };

    autoTimer = setTimeout(tick, 0);

}

async function trainFast(episodes) {

    setActivity(`Training ${episodes} episodes...`);

    const { result } = await post("/api/agent/train", { episodes: episodes });

    refreshAgent(result.agent);
    refreshBoard(result.state);

    setActivity(`Trained ${episodes} more episodes. Press Auto Play to watch.`);

}

async function forget() {

    const { result } = await post("/api/agent/forget");

    refreshAgent(result.agent);
    refreshBoard(result.state);

    setActivity("Q-table cleared. The agent knows nothing again.");

}

resetGame();
