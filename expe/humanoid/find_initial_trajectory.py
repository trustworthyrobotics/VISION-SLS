import numpy as np

from vision_sls.dyn.G1.G1_of import G1OF
from vision_sls.experiments.scenarios import HUMANOID_DATA, humanoid_weights
from vision_sls.solver.nlp_multi_goal import NLP

data = np.load(HUMANOID_DATA / "reference_traj_G1_extracted.npz")
x_ref = data["traj"]

N = x_ref.shape[0] - 1
m = G1OF()

Q, R, Qf = humanoid_weights(m)

solver = NLP(N, Q, R, m, Qf, [])

x0 = x_ref[0,:]

sol = solver.solve(x0, x_ref)

print("Unitree G1: ", sol["success"])

np.savez(HUMANOID_DATA / "G1_4.npz", 
         initial_traj=np.array(sol["primal_x"]),
         initial_input=np.array(sol["primal_u"]),
         initial_vec=np.array(sol["primal_vec"]),
         initial_dual_vec=np.array(sol["dual_vec"]),
         initial_cost=sol["cost"]
    )
