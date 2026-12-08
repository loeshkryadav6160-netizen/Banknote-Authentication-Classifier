import pandas as pd 

data = pd.DataFrame({
    "Name":["Lokesh", "Ancy", "Aashu"],
    "Age":[17, 16, 18],
    "Job":["ML", "N/A", "Data Scientist"]
}, index=[1, 2, 3])

print (data.iloc[0:])

Data_DF = pd.read_csv("BankNoteAuthentication.csv", index_col=["variance"])
print (Data_DF.to_string())

Variance = float(input("Enter the your variance:\n"))

try:
    print (Data_DF.loc[Variance])

except KeyError:
    print ("Variance not found")


