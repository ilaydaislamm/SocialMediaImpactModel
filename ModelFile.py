from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, TargetEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("Social_media_impact_on_life.csv")
df = df.drop("Student_ID",axis = 1)


#COLUMN : MOST_USED_PLATFORMS



counts_platform = df["Most_Used_Platform"].value_counts(normalize=True)*100
outliers = counts_platform[counts_platform <= 1].index
df = df[~df["Most_Used_Platform"].isin(outliers)].reset_index(drop=True)




#COLUMN : COUNTRY

counts = df["Country"].value_counts()
df["Country"] = df["Country"].apply(lambda x : x if counts[x] > 1 else "Other")




X = df.drop("Overall_Impact",axis = 1)
y = df["Overall_Impact"]

column = X.columns.to_list()

y_encoder = OrdinalEncoder(categories=[["Negative", "Neutral", "Positive"]])

y_encoded = y_encoder.fit_transform(y.values.reshape(-1,1)).ravel()

X_train,X_test,y_train,y_test = train_test_split(X,y_encoded,test_size = 0.3,random_state = 42)




gender_order = ["Male", "Female"]  # Male: 0, Female: 1
affect_order = ["No", "Yes"]       # No: 0, Yes: 1
academic_level_order = ["High School","Undergraduate","Graduate"]

transformer = ColumnTransformer([("academic_enc",OrdinalEncoder(categories=[academic_level_order]),["Academic_Level"]),
                                 
                                ("gender_enc", OrdinalEncoder(categories=[gender_order]), ["Gender"]),
                                ("affect_enc", OrdinalEncoder(categories=[affect_order]), ["Affects_Academic_Performance"]),

                                ('country_enc', TargetEncoder(), ['Country']),
                                ('platform_enc', TargetEncoder(), ['Most_Used_Platform'])],remainder="passthrough")





X_train_encoded = transformer.fit_transform(X_train,y_train)
X_test_encoded = transformer.transform(X_test)


import pickle

with open("encoders.pkl","wb") as f:
    pickle.dump({"transformer" : transformer, 
                 "y_encoder" : y_encoder,
                 "columns" : column,
                 },file=f)



print(X_train.columns)



X_train_tensor = torch.tensor(X_train_encoded,dtype=torch.float)
print(X_train_tensor.shape)

X_test_tensor = torch.tensor(X_test_encoded,dtype=torch.float)

y_train_tensor = torch.tensor(y_train,dtype=torch.long)
y_test_tensor = torch.tensor(y_test,dtype=torch.long)

class Classifier(nn.Module):
    def __init__(self):

        super().__init__()

        self.linear_layer_stack = nn.Sequential(
            nn.Linear(13,16),
            nn.ReLU(),
            nn.Linear(16,16),
            nn.ReLU(),
            nn.Linear(16,16),
            nn.ReLU(),
            nn.Linear(16,3)
        )

    def forward(self,x : torch.tensor) -> torch.tensor:

        return self.linear_layer_stack(x)


model = Classifier()

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(params=model.parameters(),lr=0.001)

epoch = 400
epoch_values = []
train_loss_values = []
test_loss_values = []
for e in range(epoch):

    model.train()

    y_train_logits = model(X_train_tensor)

    train_loss = loss_function(y_train_logits,y_train_tensor)

    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()

    with torch.inference_mode():
        
        y_logits_test = model(X_test_tensor)
        test_loss = loss_function(y_logits_test,y_test_tensor)

        # if(e % 40 == 0):
        #     print(f"Train Loss : {train_loss} --- Test Loss : {test_loss}")
        #     epoch_values.append(e)
        #     train_loss_values.append(train_loss.detach().numpy())
        #     test_loss_values.append(test_loss.detach().numpy())




# fig,ax = plt.subplots(figsize = (6,8))

# ax.plot(epoch_values,train_loss_values,label = "Train Loss",c = "blue")
# ax.plot(epoch_values,test_loss_values,label = "Test Loss",c = "red")
# ax.legend()
# plt.show()


from pathlib import Path

MODEL_PATH = Path()
MODEL_NAME = "SocialMediaAffectClassifier.pth"

MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME


torch.save(obj=model.state_dict(),f=MODEL_SAVE_PATH)














# encoders = {}
# for col in label_encoder_cols:
#     encoder = LabelEncoder()
#     encoders[col] = encoder
#     X_train[col] = encoder.fit_transform(X_train[col])
#     X_test[col] = encoder.transform(X_test[col])