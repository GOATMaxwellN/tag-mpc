# Tag MPC

Two balls on a plane, each with a max speed and a max acceleration, each steered
only by choosing an acceleration vector. **Blue** (pursuer) runs an MPC that tries to
touch **red**; **red** (evader) runs an MPC that tries to stay away.

```
backend/   Python MPC + simulator + WebSocket server   (the working implementation)
app/       Electron + React + TypeScript visualiser
cpp/       C++17 reference implementation of the same MPC (headless demo)
docs/      MPC_EXPLAINED.md: the math, mapped onto the code
```

Everything installs locally: Python packages go in `backend/.venv`, and npm
packages (including Electron) go in `app/node_modules`. The only runtime dependency
outside the standard libraries is `websockets` for Python.

## Setup (once)

```bash
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # macOS/Linux: .venv/bin/python
cd ../app
npm install
```

## Run the desktop app

```bash
cd app
npm start        # builds the UI, opens Electron, Electron starts the Python server
```

For UI development with hot reload, use `npm run dev`.

In the app you can drag either ball to move it. The right-hand panel changes speed
and acceleration limits, horizon, solver iterations and the opponent-prediction
model live. Solid lines are each ball's MPC plan; dashed lines are each ball's
forecast of the other.

## Tests / headless runs

```bash
cd backend
.venv/Scripts/python -m tests.test_mpc            # gradient check + 60 s game per prediction mode
.venv/Scripts/python -m tests.trace best_response 30
```

## C++ version

`cpp/` mirrors the Python solver one-to-one and needs no libraries:

```bash
cd cpp
cmake -B build && cmake --build build
./build/tag_demo > run.csv
```

See [docs/MPC_EXPLAINED.md](docs/MPC_EXPLAINED.md) for how it all works.
