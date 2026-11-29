"""External regression test. Never imported by the inference agent."""
from pathlib import Path
import numpy as np

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.planning.structured_agent import StructuredOfficialAgent

FIXTURES = Path(__file__).resolve().parent / "regression"

def main():
    agent = StructuredOfficialAgent()

    for scene in (952166, 926033):
        tape = np.load(
            FIXTURES / f"{scene}_actions.npy",
            allow_pickle=False,
        )

        env = VariedBoxEnv(
            seed=scene,
            resolution=128,
            time_limit=180.0,
        )

        agent.reset(None)

        try:
            for t in range(0, len(tape), 5):
                frame = np.concatenate(list(env.render()), axis=1)
                block = agent.step(frame)

                np.testing.assert_allclose(
                    block,
                    tape[t:t+5],
                    rtol=0,
                    atol=1e-7,
                    err_msg=f"scene={scene}, tick={t}",
                )

                for action in block:
                    env.step(action.copy())

            print("[PASS] Portable action regression", scene)

        finally:
            env.close()

if __name__ == "__main__":
    main()
