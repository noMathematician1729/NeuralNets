from sklearn.datasets import fetch_openml
import numpy as num
from conv import Conv3x3
from maxpool import MaxPool2
from softmax import Softmax

mnist = fetch_openml('mnist_784', version=1, as_frame=False)

X, y = mnist['data'], mnist['target']

y = y.astype(num.int8)

X = X.reshape(-1, 28, 28)
x_train, x_test = X[:1000], X[1000:]
y_train, y_test = y[:1000], y[1000:]

print(x_train.shape, y_train.shape) 


train_images = x_train
train_labels = y_train
test_images = x_test
test_labels = y_test

conv=Conv3x3(8)
pool=MaxPool2()
softmax = Softmax(13*13*8,10)

def forward(image,label):
  out = conv.forward((image / 255) - 0.5)
  out = pool.forward(out)
  out = softmax.forward(out)

  loss = -num.log(out[label])
  acc = 1 if num.argmax(out) == label else 0

  return out, loss, acc

def train(im, label, lr=.005):
  out, loss, acc = forward(im, label)

  gradient = num.zeros(10)
  gradient[label] = -1 / out[label]

  # Backprop
  gradient = softmax.backprop(gradient, lr)
  gradient = pool.backprop(gradient)
  gradient = conv.backprop(gradient,lr)

  return loss, acc

print('MNIST CNN initialized!')

for epoch in range(1):
  print('--- Epoch %d ---' % (epoch + 1))
  perm = num.random.permutation(len(train_images))
  train_images = train_images[perm]
  train_labels = train_labels[perm]

  #Train
  loss = 0
  num_correct = 0

  for i, (im, label) in enumerate(zip(train_images, train_labels)):
    if i > 0 and i % 100 == 99:
      print(
        '[Step %d] Past 100 steps: Average Loss %.3f | Accuracy: %d%%' %
        (i + 1, loss / 100, num_correct)
      )
      loss = 0
      num_correct = 0

    l, acc = train(im, label)
    loss += l
    num_correct += acc

print('\n--- Testing the CNN ---')
loss = 0
num_correct = 0
for im, label in zip(train_images, train_labels):
  _, l, acc = forward(im, label)
  loss += l
  num_correct += acc

num_tests = len(train_images)
print('Test Loss:', loss / num_tests)
print('Test Accuracy:', num_correct / num_tests)
