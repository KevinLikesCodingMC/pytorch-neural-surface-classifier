import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import model

cmap = LinearSegmentedColormap.from_list("", ["#F49629", "#FFFFFF", "#0C79BD"])

def t_xor(x, y):
	l = x < 0.5
	r = y < 0.5
	if l ^ r: return 1
	else: return - 1

def t_circle(x, y):
	r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
	if r < 0.3: return 1
	else: return - 1

def t_check(x, y):
	x = int(x * 4)
	y = int(y * 4)
	if (x + y) & 1: return 1
	else: return - 1

def t_ring(x, y):
	r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
	if 0.2 < r < 0.4: return 1
	else: return - 1

def t_spiral(x, y, s = 10):
	x -= 0.5; y -= 0.5
	a = np.arctan2(y, x)
	r = np.sqrt(x * x + y * y)
	if (a + r * s) % (np.pi * 2) < np.pi: return 1
	else: return - 1

def target(x, y):
	return t_xor(x, y)

pn = 100
px = np.random.rand(pn)
py = np.random.rand(pn)
# px = np.concatenate([np.random.rand(pn), np.random.uniform(0.3, 0.7, 100)])
# py = np.concatenate([np.random.rand(pn), np.random.uniform(0.3, 0.7, 100)])
# px = np.concatenate([np.random.rand(pn), np.random.uniform(0.3, 0.7, 100), np.random.uniform(0.4, 0.6, 100)])
# py = np.concatenate([np.random.rand(pn), np.random.uniform(0.3, 0.7, 100), np.random.uniform(0.4, 0.6, 100)])
label = np.array([target(x, y) for x, y in zip(px, py)])

x_t = torch.from_numpy(np.vstack((px, py)).T).float()
l_t = torch.from_numpy(label).float().view(- 1, 1)

model = model.Net1()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.03)

side = np.linspace(0, 1, 100)
sx, sy = np.meshgrid(side, side)
g_t = torch.tensor(np.vstack([sx.ravel(), sy.ravel()]).T).float()

plt.ion()
fig, ax = plt.subplots()

epochs = 200
step = 1

for epoch in range(1, epochs + 1):
	if not plt.fignum_exists(fig.number):
		break

	z = model(x_t)
	loss = criterion(z, l_t)
	optimizer.zero_grad()
	loss.backward()
	optimizer.step()

	if epoch % step == 0:
		with torch.no_grad():
			z = model(g_t)
		data = z.reshape(100, 100).numpy()

		ax.clear()
		ax.scatter(px, py, c = label, cmap = cmap, edgecolors = 'w')
		ax.imshow(data, extent = [0, 1, 0, 1], origin = 'lower', cmap = cmap)
		ax.set_title(f"Epoch: {epoch}  Loss: {loss.item() : .4f}")
		# plt.savefig(f"frames/{str(epoch // step).zfill(5)}.png", dpi = 150)
		plt.pause(0.01)

plt.ioff()
plt.show()
