const ARROWS = { UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→" };

let policy = {};        // best-known action per cell, e.g. {"0,0": "DOWN"}
let memoryMoves = {};   // the moves saved in memory, in the same form
let lastState = null;   // the board as last drawn
let autoTimer = null;   // set while Auto Play is running

function memoryOnly() {
    return document.getElementById("memory-only").checked;
}

// The number typed in a box, or null (with a message) if it is not allowed.
function readNumber(id, name) {

    const input = document.getElementById(id);
    const value = Number(input.value);
    const lowest = Number(input.min);
    const highest = Number(input.max);

    if (!Number.isInteger(value) || value < lowest || value > highest) {
        setActivity(`${name} must be a whole number from ${lowest} to ${highest}.`);
        input.focus();
        return null;
    }

    return value;

}

function setActivity(text) {
    document.getElementById("activity").textContent = text;
}

function refreshBoard(state) {

    lastState = state;

    // While running from memory, the arrows show what memory holds.
    const fromMemory = memoryOnly();
    const arrows = fromMemory ? memoryMoves : policy;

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
            else if (arrows[`${x},${y}`]) {
                // What the agent (or its memory) thinks is the best move from here
                element.textContent = ARROWS[arrows[`${x},${y}`]];
                element.classList.add("arrow");

                if (fromMemory) {
                    element.classList.add("from-memory");
                }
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

function stopAuto() {

    if (autoTimer !== null) {
        clearTimeout(autoTimer);
        autoTimer = null;
    }

    document.getElementById("auto").textContent = "▶ Auto Play";

}

async function agentStep() {

    if (memoryOnly()) {
        await memoryStep();
        return;
    }

    const maxSteps = readNumber("max-steps", "Moves per episode");

    if (maxSteps === null) {
        stopAuto();
        return;
    }

    const { ok, result } = await post("/api/agent/step", { max_steps: maxSteps });

    if (!ok) {
        stopAuto();
        setActivity(result.error || "Something went wrong.");
        return;
    }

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
        stopAuto();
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

async function trainFast() {

    const episodes = readNumber("episodes", "Episodes");

    if (episodes === null) {
        return;
    }

    const maxSteps = readNumber("max-steps", "Moves per episode");

    if (maxSteps === null) {
        return;
    }

    stopAuto();
    setActivity(`Training ${episodes} episodes of up to ${maxSteps} moves...`);

    const started = performance.now();

    const { ok, result } = await post("/api/agent/train", {
        episodes: episodes,
        max_steps: maxSteps
    });

    if (!ok) {
        setActivity(result.error || "Training failed.");
        return;
    }

    const seconds = ((performance.now() - started) / 1000).toFixed(2);

    refreshAgent(result.agent);
    refreshBoard(result.state);

    setActivity(
        `Trained ${episodes} more episodes (up to ${maxSteps} moves each) in ${seconds}s. ` +
        `Average reward ${result.average_reward}. Save the best moves to memory, ` +
        `or press Auto Play to watch.`
    );

}

// ---------- Memory: the best move per cell ----------

function refreshMemory(info) {

    memoryMoves = info.moves;

    document.getElementById("memory-info").textContent =
        info.cells === 0
            ? "Memory is empty."
            : `Memory holds the best move for ${info.cells} cells, ` +
              `saved after ${info.episodes} episodes of training.`;

    if (lastState) {
        refreshBoard(lastState);
    }

}

async function loadMemory() {
    const response = await fetch("/api/memory");
    refreshMemory(await response.json());
}

async function saveMemory() {

    const { ok, result } = await post("/api/memory/save");

    if (!ok) {
        setActivity(result.error || "Could not save to memory.");
        await loadMemory();
        return;
    }

    refreshMemory(result);
    setActivity(`💾 Saved the best move for ${result.cells} cells to memory.`);

}

async function clearMemory() {

    const { result } = await post("/api/memory/clear");

    stopAuto();
    refreshMemory(result);
    setActivity("Memory cleared.");

}

function toggleMemoryOnly() {

    stopAuto();

    if (lastState) {
        refreshBoard(lastState);
    }

    setActivity(
        memoryOnly()
            ? "🧠 Memory only: One Move and Auto Play now follow the saved moves."
            : "Learning mode: the agent explores and learns again."
    );

}

async function memoryStep() {

    const maxSteps = readNumber("max-steps", "Moves per episode");

    if (maxSteps === null) {
        stopAuto();
        return;
    }

    const { ok, result } = await post("/api/memory/step", { max_steps: maxSteps });

    if (!ok) {
        stopAuto();
        setActivity(result.error || "Something went wrong.");
        return;
    }

    refreshBoard(result.state);

    if (result.new_run) {
        setActivity("🧠 Back at the start. Running from memory again.");
        return;
    }

    const cell = `(${result.from[0]}, ${result.from[1]})`;

    if (!result.action) {
        stopAuto();
        setActivity(`🧠 Stopped at ${cell}: ${result.reason} Train more and save again.`);
        return;
    }

    let text = `🧠 ${cell} remembered ${result.action} → reward ${result.last_reward}.`;

    if (result.done) {
        text += ` 🎉 Goal reached in ${result.state.moves} moves, ` +
                `total reward ${result.state.reward}.`;
    }
    else if (result.stuck) {
        stopAuto();
        text += ` Stopped: ${result.reason} Train more and save again.`;
    }

    setActivity(text);

}

async function forget() {

    const { result } = await post("/api/agent/forget");

    refreshAgent(result.agent);
    refreshBoard(result.state);

    setActivity("Q-table cleared. The agent knows nothing again.");

}

resetGame().then(loadMemory);
