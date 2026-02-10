import torch
import torch.nn as nn

class Net1(nn.Module):
	def __init__(self):
		super(Net1, self).__init__()
		self.layer1 = nn.Linear(2, 4)
		self.layer2 = nn.Linear(4, 1)
	def forward(self, x):
		x = torch.tanh(self.layer1(x))
		x = torch.tanh(self.layer2(x))
		return x

class Net2(nn.Module):
	def __init__(self):
		super(Net2, self).__init__()
		self.layer1 = nn.Linear(2, 6)
		self.layer2 = nn.Linear(6, 6)
		self.layer3 = nn.Linear(6, 1)
	def forward(self, x):
		x = torch.tanh(self.layer1(x))
		x = torch.tanh(self.layer2(x))
		x = torch.tanh(self.layer3(x))
		return x

class Net3(nn.Module):
	def __init__(self):
		super(Net3, self).__init__()
		self.layer1 = nn.Linear(2, 8)
		self.layer2 = nn.Linear(8, 8)
		self.layer3 = nn.Linear(8, 1)
	def forward(self, x):
		x = torch.tanh(self.layer1(x))
		x = torch.tanh(self.layer2(x))
		x = torch.tanh(self.layer3(x))
		return x

class Net4(nn.Module):
	def __init__(self):
		super(Net4, self).__init__()
		self.layer1 = nn.Linear(2, 16)
		self.layer2 = nn.Linear(16, 16)
		self.layer3 = nn.Linear(16, 16)
		self.layer4 = nn.Linear(16, 1)
	def forward(self, x):
		x = torch.tanh(self.layer1(x))
		x = torch.tanh(self.layer2(x))
		x = torch.tanh(self.layer3(x))
		x = torch.tanh(self.layer4(x))
		return x
