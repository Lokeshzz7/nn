import numpy as np
import pandas as pd
from functions import generate_data
from functions import get_weighted_sum
from functions import sigmoid
from functions import cross_entropy
from functions import update_weights
from functions import update_bias

bias = 0.5
l_rate = 0.1
epochs = 10
epoch_loss = []

def train_model(data,weights,bias,l_rate,epochs):

    for k in range(epochs):
        iloss = []
        for i in range(len(data)):
            feature = data.loc[i][:-1]
            target = data.loc[i][-1]
            w_sum = get_weighted_sum(feature,weights,bias)
            prediction = sigmoid(w_sum)
            loss = cross_entropy(target,prediction)
            iloss.append(loss)
            weights = update_weights(weights,l_rate,target,prediction,feature)
            bias = update_bias(bias,l_rate,target,prediction)

        avg_loss = sum(iloss)/len(iloss)
        epoch_loss.append(avg_loss)
        print("************")
        print("epoch",k)
        print(avg_loss)

data,weights = generate_data(4,3)
print(data,weights)

train_model(data,weights,bias,l_rate,epochs)


df = pd.DataFrame(epoch_loss)
df_plot = df.plot(kind="line", grid=True)
df_plot
    