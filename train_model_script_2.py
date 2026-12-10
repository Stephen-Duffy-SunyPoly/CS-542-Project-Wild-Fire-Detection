# Script 2

from thermalModel import ThermalModel
from imageModel import ImageModel
import dataLoad
import torch
from torch import nn
import torchmetrics
from torchmetrics import Precision
from torchmetrics.classification import BinaryPrecision, BinaryRecall, BinaryF1Score, BinaryAccuracy, BinaryConfusionMatrix, BinaryROC

def test_function(model, dataloader, loss_fn):
    model.eval()

    total_loss = 0.0
    correct = 0
    total_acc = 0
    total_losses = 0

    with torch.no_grad():
        for x, y in dataloader:
            device="cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "mps" if torch.mps.is_available() else "cpu"
            x = x.to(dataLoad.device)
            y = y.to(dataLoad.device)

            y_pred = model(x)
            
            total_loss += loss_fn(y_pred, y).item()

            predicted = torch.threshold(y_pred.data, 0.5, 0)
            predicted_neg = torch.threshold(-y_pred.data, -0.5, -1)
            predicted = -predicted_neg # this just sets them as binary labels
            


            correct += (predicted == y).sum().item()
            
            # print(predicted.cpu(), y.cpu(), (predicted == y).sum().cpu())
            total_acc += y.size(0)
            total_losses += 1

    loss = total_loss / total_losses

    accuracy = 100 * correct / total_acc
    print(y)
    print(predicted)
    #precision = Precision(task='binary', average='macro', num_classes=2)
    acc_met = BinaryAccuracy().to(device)
    precision_met = BinaryPrecision().to(device)
    recall_met = BinaryRecall().to(device)
    f1_met = BinaryF1Score().to(device)
    cm_met = BinaryConfusionMatrix().to(device)    
    rocmetric = BinaryROC().to(device)
    
    
    accuracy = acc_met(predicted, y)
    precision = precision_met(predicted, y)
    recall = recall_met(predicted, y)
    f1_score = f1_met(predicted, y)
    cm = cm_met(predicted, y)
    #rocmetric.update(predicted, y)
    roc=1
    acc = acc_met.compute() 
    
    return loss, acc, precision, recall, f1_score, cm, roc


def model_training_function_single_pass(model, dataloader, loss_fn, optimizer):
    model.train()  # set the model to training mode

    total_loss = 0.0
    correct = 0
    total = 0

    for batch, (x, y) in enumerate(dataloader):
        # ensure the training data is on the correct device
        x = x.to(dataLoad.device)
        y = y.to(dataLoad.device)

        # zero the optimiser
        optimizer.zero_grad()
        # genraete the predictions
        y_pred = model(x)

        loss = loss_fn(y_pred, y)  # calculate the loss
        loss.backward()  # update the weights (back propagation)
        optimizer.step()  # set the optimiser

        total_loss += loss.item() * x.size(0)  # add to total loss

        total += y.size(0)

        # if batch % 10 == 0:
        #     print(f"Batch {batch}: Loss {loss}")
    total_loss = total_loss / total
    return total_loss


class ModelTrainer:
    def __init__(self, model, data_loader, name, lr=0.01, epochs=100):
        self.model = model
        self.epochs = epochs
        self.learning_rate = lr
        self.loss_fn = nn.BCELoss()
        #build an optimizer that only modifies components that are not frozen
        self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.learning_rate)
        self.data_loader = data_loader
        self.name = name

    def train(self, validation_data_loader=None):
        for epoch in range(self.epochs):
            loss = model_training_function_single_pass(self.model, self.data_loader, self.loss_fn, self.optimizer)
            print("EEEP ", epoch, " loss: ", loss)
            if epoch != 0 and epoch % 100 != 0:
                _, train_acc, train_prec, train_rec, train_f1, train_cm, roc = test_function(self.model, self.data_loader, self.loss_fn)
                print("train accuracy: ", train_acc.item(), "train precision: ", train_prec.item(), "train recall: ", train_rec, "train f1:", train_f1.item())
                print("train cm: ")
                print(train_cm)
                if validation_data_loader is not None:
                    _, val_acc, val_prec, val_rec, val_f1, val_cm, roc = test_function(self.model, validation_data_loader, self.loss_fn)
                    print("validation accuracy: ", val_acc.item(), "Validation precision: ", val_prec.item(), "validation rec: ", val_rec.item(), "Validation F1: ", val_f1.item())
                    print("cm: ") 
                    print(val_cm)
            else: 
                torch.save(self.model.state_dict(), self.name + "_model_t_" + str(epoch) + ".pth")
                print("saved: " + self.name + "_model_t_" + str(epoch) + ".pth")


def load_thermal_model(create=False):
    model = None
    if create:
        model = ThermalModel().to(dataLoad.device)
    else:
        model = ThermalModel()
        model.load_state_dict(torch.load('thermal_model.pth', map_location=torch.device('cpu')))
        # this allows for it to run on a device different than the one it was trained on
        model = model.to(dataLoad.device)
    return model

def load_Image_model(create=False):
    model = None
    if create:
        model = ImageModel().to(dataLoad.device)
    else:
        model = ImageModel()
        model.load_state_dict(torch.load('image_model.pth', map_location=torch.device('cpu')))
        # this allows for it to run on a device different than the one it was trained on
        model = model.to(dataLoad.device)
    return model

to_train="image"

if __name__ == '__main__':
    if to_train == "thermal":
        dataLoad.loadThermalData()
        thermal_model = load_thermal_model(True)

        model_trainer = ModelTrainer(thermal_model, dataLoad.thermal_train_data_loader,"thermal", 0.0001, 100)
        model_trainer.train(validation_data_loader=dataLoad.thermal_validation_data_loader)
        torch.save(thermal_model.state_dict(), "thermal_model.pth")
        print("done, saved thermal_model.pth")
        _, train_acc, train_prec, train_recall, train_f1, train_cm, roc = test_function(thermal_model, dataLoad.thermal_train_data_loader, nn.BCELoss())
        print("train accuracy: ", train_acc.item(), "train precision: ", train_prec.item(), "train recall: ", train_recall.item(), "train_f1: ", train_f1.item())
        _, val_acc, val_prec, val_recall, val_f1, val_cm, roc = test_function(thermal_model, dataLoad.thermal_validation_data_loader, nn.BCELoss())
        print("val cm: ")
        print(val_cm)
        print("validation accuracy: ", val_acc.item(), "val precision: ", val_prec.item(), "val recall: ", val_recall.item(), "val_f1: ", val_f1.item())
        _, test_acc, test_prec, test_recall, test_f1, test_cm, roc = test_function(thermal_model, dataLoad.thermal_test_data_loader, nn.BCELoss())
        print("test accuracy: ", test_acc.item(), "test precision: ", test_prec.item(), "test recall: ", test_recall.item(), "test f1: ", test_f1.item())
        print("test cm: ")
        print(test_cm)

    elif to_train == "image":
        dataLoad.loadRGBData()
        image_model = load_Image_model(True)

        model_trainer = ModelTrainer(image_model, dataLoad.rgb_train_data_loader, "image", 0.0001, 5)
        model_trainer.train(validation_data_loader=dataLoad.rgb_validation_data_loader)
        torch.save(image_model.state_dict(), "image_model.pth")
        print("done, saved image_model.pth")
        _, train_acc, train_prec, train_recall, train_f1, train_cm, roc = test_function(image_model, dataLoad.rgb_train_data_loader, nn.BCELoss())
        print("train accuracy: ", train_acc.item(), "train precision: ", train_prec.item(), "train recall: ", train_recall.item(), "train_f1: ", train_f1.item())
        _, val_acc, val_prec, val_recall, val_f1, val_cm, roc = test_function(image_model, dataLoad.rgb_validation_data_loader, nn.BCELoss())
        print("validation accuracy: ", val_acc.item(), "val precision: ", val_prec.item(), "val recall: ", val_recall.item(), "val_f1: ", val_f1.item())
        _, test_acc, test_prec, test_recall, test_f1, test_cm, roc = test_function(image_model, dataLoad.rgb_test_data_loader, nn.BCELoss())
        print("test accuracy: ", test_acc.item(), "test precision: ", test_prec.item(), "test recall: ", test_recall.item(), "test f1: ", test_f1.item())
        #fig, _ = roc.plot(score=True)
        #plot.show(fig)
        
        print("test cm: ")
        print(test_cm)
