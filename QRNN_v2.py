import math as m
import numpy as np
import pandas as pd
import time
import os
from datetime import datetime
from pyqpanda import *
from pyvqnet.nn.module import Module
from pyvqnet.qnn.quantumlayer import QuantumLayer
from pyvqnet.optim import adam
from pyvqnet.nn.loss import MeanSquaredError
from pyvqnet.tensor import tensor
from pyvqnet.tensor import QTensor

start = time.time()
CURRENT_GATE = "phase"

param_num = 30
qbit_num = 6
epoch = 3
n = 7
weight_log_interval = 10

df = pd.read_csv("datasets/train_weather.csv")

gate_list = [
    "phase","t", "s",
    "u3",
    "identity"
]

data_list = {
    'Atmospheric Pressure': list(df.loc[:, 'Atmospheric Pressure']),
    'Minimum Temperature': list(df.loc[:, 'Minimum Temperature']),
    'Maximum Temperature': list(df.loc[:, 'Maximum Temperature']),
    'Relative Humidity': list(df.loc[:, 'Relative Humidity']),
    'Wind Speed': list(df.loc[:, 'Wind Speed'])
}

def scalar(x):
    return float(x.item()) if hasattr(x, "item") else float(x)

def log(msg):
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] {msg}")

# ---------------- Quantum Circuit ---------------- #

def U_in(qubits, X_t):
    circuit = create_empty_circuit()
    theta_in = m.acos(X_t.item())
    circuit << RY(qubits[0], theta_in) \
            << RY(qubits[1], theta_in) \
            << RY(qubits[2], theta_in)
    return circuit

def U_theta(qubits, params):
    circuit = create_empty_circuit()
    for i in range(6):
        circuit << RX(qubits[i], scalar(params[3 * i])) \
                << RZ(qubits[i], scalar(params[3 * i + 1])) \
                << RX(qubits[i], scalar(params[3 * i + 2]))
    return circuit

def H_gate(qubits, params):
    global CURRENT_GATE
    circuit = create_empty_circuit()

    for i in range(6):
        angle = scalar(params[i])

        # if CURRENT_GATE == "ry":
        #     circuit << RY(qubits[i], angle)
        # elif CURRENT_GATE == "rx":
        #     circuit << RX(qubits[i], angle)
        # elif CURRENT_GATE == "rz":
        #     circuit << RZ(qubits[i], angle)
        # elif CURRENT_GATE == "h":
        #     circuit << H(qubits[i])
        # elif CURRENT_GATE == "x":
        #     circuit << X(qubits[i])
        # elif CURRENT_GATE == "y":
        #     circuit << Y(qubits[i])
        # elif CURRENT_GATE == "z":
        #     circuit << Z(qubits[i])
        # if CURRENT_GATE == "sx":
        #     circuit << SX(qubits[i])
        if CURRENT_GATE == "phase":
            circuit << RZ(qubits[i], angle)
        elif CURRENT_GATE == "t":
            circuit << T(qubits[i])
        elif CURRENT_GATE == "s":
            circuit << S(qubits[i])
        elif CURRENT_GATE == "u3":
            circuit << RX(qubits[i], angle) \
                    << RZ(qubits[i], angle) \
                    << RX(qubits[i], angle)
        elif CURRENT_GATE == "identity":
            pass
        else:
            raise ValueError(f"Unsupported gate {CURRENT_GATE}")

    return circuit

def H_ZZ(qubits, params):
    circuit = create_empty_circuit()
    for i in range(5):
        circuit << CNOT(qubits[i], qubits[i + 1]) \
                << RZ(qubits[i + 1], scalar(params[i])) \
                << CNOT(qubits[i], qubits[i + 1])
    circuit << CNOT(qubits[5], qubits[0]) \
            << RZ(qubits[0], scalar(params[5])) \
            << CNOT(qubits[5], qubits[0])
    return circuit

def QRNN_VQC(qubits, params):
    params1 = params[0:18]
    params2 = params[18:24]
    params3 = params[24:30]
    circuit = create_empty_circuit()
    circuit << U_theta(qubits, params1) \
            << H_gate(qubits, params2) \
            << H_ZZ(qubits, params3)
    return circuit

# ---------------- Quantum Backend ---------------- #

def QCircuit(input, weights, qlist, clist, machine):
    Amplitude = input[0:-1]
    x = input[-1]
    params = weights.squeeze()
    prog = QProg()
    circuit = create_empty_circuit()
    circuit << U_in(qlist, x)

    qvec = QVec()
    qvec.append(qlist[3])
    qvec.append(qlist[4])
    qvec.append(qlist[5])
    circuit << amplitude_encode(qvec, Amplitude.tolist(), False)

    circuit << QRNN_VQC(qlist, params[0:30])
    prog << circuit
    prob = list(machine.prob_run_dict(prog, qlist[0], -1).values())
    return prob

def Amplitude_Cacu(input, params):
    params = params.squeeze()
    Amplitude = input[0][0:-1]
    x = input[0][-1]
    qvm = CPUQVM()
    qvm.init_qvm()
    qubits = qvm.qAlloc_many(6)

    prog = QProg()
    circuit = create_empty_circuit()
    circuit << U_in(qubits, x)

    qvec = QVec()
    qvec.append(qubits[3])
    qvec.append(qubits[4])
    qvec.append(qubits[5])
    circuit << amplitude_encode(qvec, Amplitude.to_numpy(), False)

    circuit << QRNN_VQC(qubits, params[0:30])
    prog << circuit
    Amplitude_2 = qvm.prob_run_list(prog, [qubits[3], qubits[4], qubits[5]], -1)
    qvm.finalize()
    return np.sqrt(np.array(Amplitude_2), dtype=np.float32)

# ---------------- Model ---------------- #

class QRNNModel(Module):
    def __init__(self):
        super(QRNNModel, self).__init__()
        self.pqc = QuantumLayer(QCircuit, param_num, "cpu", qbit_num)
        self.Amplitude = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def forward(self, X_t):
        xin = X_t[0]

        x_min = tensor.min(xin)
        x_max = tensor.max(xin)
        xin = (xin - x_min) / (x_max - x_min)
        X_t = (X_t - x_min) / (x_max - x_min + 1e-8)

        for t in range(X_t.shape[1]):
            x_step = QTensor(xin[t].to_numpy().astype(np.float32))
            amp_tensor = QTensor(self.Amplitude.astype(np.float32))
            inp = tensor.concatenate([amp_tensor, x_step], 0)
            inp = tensor.unsqueeze(inp)

            out = self.pqc(inp)[0][1]
            param = np.array(self.pqc.parameters())[0].reshape((-1,))
            self.Amplitude = Amplitude_Cacu(inp, param)

        return tensor.unsqueeze(out, 0)

# ---------------- Training ---------------- #

def train(model, optimizer, MseLoss, data):
    data_P_cha = [data[i+1] - data[i] for i in range(len(data)-1)]

    x_train = np.array([data_P_cha[i:i+n] for i in range(len(data_P_cha)-n)])
    y_train = np.array([data_P_cha[i+n] for i in range(len(data_P_cha)-n)])

    for ep in range(epoch):
        model.train()
        loss = 0

        for i in range(len(x_train)):
            d = QTensor(x_train[i:i+1].astype(np.float32))
            true = QTensor(y_train[i:i+1].astype(np.float32)).reshape([1,1])

            optimizer.zero_grad()
            output = model(d)
            losss = MseLoss(true, output)
            losss.backward()
            optimizer._step()
            loss += losss.item()

        log(f"Epoch {ep+1} Avg Loss {loss/len(x_train):.6f}")

    raw_params = model.pqc.parameters()[0].reshape((-1,))
    return np.array([scalar(p) for p in raw_params], dtype=np.float32)

# ---------------- Prediction ---------------- #

def dump_predictions(model, zhibiao, gate):
    test_data = pd.read_csv("datasets/test_weather.csv")
    Data = list(test_data.loc[:, zhibiao])
    Data_cha = [Data[i+1] - Data[i] for i in range(len(Data)-1)]

    predictions = []

    for j in range(len(Data)-n-1):
        X_t_cha = np.array(Data_cha[j:j+n+1])
        X_t = np.array(Data[j:j+n+2])

        X_t_min = min(X_t_cha[:n])
        X_t_max = max(X_t_cha[:n])
        X_t_cha = (X_t_cha - X_t_min) / (X_t_max - X_t_min)
        xin = X_t_cha[:-1].reshape(1,-1)

        Y_prediction = scalar(model(QTensor(xin.astype(np.float32))))
        Y_prediction = Y_prediction*(X_t_max-X_t_min)+X_t_min
        Y_prediction = X_t[n] + scalar(Y_prediction)
        predictions.append(Y_prediction)

    os.makedirs(f"predictions_{gate}", exist_ok=True)
    safe_name = zhibiao.replace(" ", "_")
    np.savetxt(f"predictions_{gate}/{safe_name}_predictions.txt", predictions)

# ---------------- Main ---------------- #

if __name__ == '__main__':
    log("Program started")

    for gate in gate_list:
        CURRENT_GATE = gate
        log(f"Running model with gate: {gate.upper()}")

        model = QRNNModel()
        optimizer = adam.Adam(model.parameters(), lr=0.005)
        MseLoss = MeanSquaredError()

        for name, data in data_list.items():
            log(f"Training {name} with gate {gate}")
            param = train(model, optimizer, MseLoss, data)

            os.makedirs(f"best_params_{gate}", exist_ok=True)
            safe_name = name.replace(" ", "_")
            np.savetxt(f"./best_params_{gate}/{safe_name}.txt", param)

            dump_predictions(model, name, gate)

        log(f"Gate {gate.upper()} COMPLETE")

    log(f"Total runtime: {time.time()-start:.2f} seconds")