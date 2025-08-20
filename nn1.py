import numpy as num

def sigmoid(x):
    fx = 1/(1+num.exp(-x))
    return fx

def deriv_sigmoid(x):
    fx = sigmoid(x)
    return fx*(1-fx)

def mse_loss(yTrue, yPred):
    return ((yTrue-yPred)**2).mean()

class Neuron:
    def __init__(self):
        self.w1 = num.random.normal()
        self.w2 = num.random.normal()
        self.w3 = num.random.normal()
        self.w4 = num.random.normal()
        self.w5 = num.random.normal()
        self.w6 = num.random.normal()

        self.b1 = num.random.normal()
        self.b2 = num.random.normal()
        self.b3 = num.random.normal()

    def feedForward(self,x):
        h1 = sigmoid(self.w1 * x[0]+self.w2*x[1]+self.b1)
        h2 = sigmoid(self.w3 * x[0]+self.w4*x[1]+self.b2)
        o1 = sigmoid(self.w5 * h1 + self.w6*h2+self.b3)

        return o1
    
    def train(self,data,allY):
        learn_rate = 0.1
        epochs = 1000

        for epoch in range(epochs):
            for x,y in zip(data,allY):
                sum_h1 = self.w1 * x[0]+self.w2*x[1]+self.b1
                h1 = sigmoid(sum_h1)

                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = sigmoid(sum_h2)

                sum_o1 = self.w5 *  h1+ self.w6 * h2 + self.b3
                o1 = sigmoid(sum_o1)

                y_pred = o1

                dL_dYpred = -2 *(y-y_pred)

                #Neuron o1
                dYpred_dW5 = h1 * deriv_sigmoid(sum_o1)
                dYpred_dW6 = h2 * deriv_sigmoid(sum_o1)
                dYpred_dB3 = deriv_sigmoid(sum_o1)

                dYpred_dh1 = self.w5 * deriv_sigmoid(sum_o1)
                dYpred_dh2 = self.w6 * deriv_sigmoid(sum_o1)

                #Neuron h1
                dH1_dW1 = x[0]*deriv_sigmoid(sum_h1)
                dH1_dW2 = x[1]*deriv_sigmoid(sum_h1)
                dH1_dB1 = deriv_sigmoid(sum_h1)

                #Neuron h2
                dH2_dW3 = x[0]*deriv_sigmoid(sum_h2)
                dH2_dW4 = x[1]*deriv_sigmoid(sum_h2)
                dH2_dB2 = deriv_sigmoid(sum_h2)

                # --update wieghts and heights
                #Neuron h1
                self.w1 -= learn_rate * dL_dYpred * dYpred_dh1 * dH1_dW1
                self.w2 -= learn_rate * dL_dYpred * dYpred_dh1 * dH1_dW2
                self.b1 -= learn_rate * dL_dYpred * dYpred_dh1 * dH1_dB1

                #Neuron h2
                self.w3 -= learn_rate * dL_dYpred * dYpred_dh2 * dH2_dW3
                self.w4 -= learn_rate * dL_dYpred * dYpred_dh2 * dH2_dW4
                self.b2 -= learn_rate * dL_dYpred * dYpred_dh2 * dH2_dB2

                #Neuron o1
                self.w5 -= learn_rate * dL_dYpred * dYpred_dW5
                self.w6 -= learn_rate * dL_dYpred * dYpred_dW6
                self.b3 -= learn_rate * dL_dYpred * dYpred_dB3
            
            if epoch %10 ==0:
                y_preds = num.apply_along_axis(self.feedForward,1,data)
                loss = mse_loss(allY,y_preds)
                #print("Epoch %d loss: %.3f" % (epoch, loss))

#Define Dataset
data = num.array([
    [-2,-1],
    [25,6],
    [17,4],
    [-15,-6],
    [-12,6],
])
allYTrue = num.array([
    1,
    0,
    0,
    1,
    0,
])

network = Neuron()
network.train(data,allYTrue)

yash = num.array([8,1]) 
print("Yash: %.3f" % network.feedForward(yash))
