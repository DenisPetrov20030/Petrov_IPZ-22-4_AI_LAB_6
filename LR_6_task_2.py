import pandas as pd

data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(data)
TARGET = "Play"
FEATURES = ["Outlook", "Humidity", "Wind"]

print("=== 1. Частотні таблиці та таблиці правдоподібності ===")

freq_tables = {}
likelihood = {}

for feature in FEATURES:
    # Крок 1: Частотна таблиця
    freq_table = pd.crosstab(df[feature], df[TARGET])
    freq_tables[feature] = freq_table
    
    # Крок 2: Таблиця правдоподібності
    p_yes_sum = freq_table["Yes"].sum()
    p_no_sum = freq_table["No"].sum()
    
    p_yes_like = (freq_table["Yes"] / p_yes_sum).round(4)
    p_no_like = (freq_table["No"] / p_no_sum).round(4)
    
    prob_table = pd.DataFrame({
        "P(значення | Yes)": p_yes_like,
        "P(значення | No)": p_no_like
    })
    likelihood[feature] = prob_table
    
    print(f"\n--- Частотна таблиця для {feature} ---")
    print(freq_table.rename_axis(feature).rename_axis('Play', axis=1))
    print(f"\n--- Таблиця правдоподібності для {feature} ---")
    print(prob_table)


# 3. Апріорні ймовірності
p_yes = (df[TARGET] == "Yes").mean()
p_no = 1 - p_yes
print(f"\n\n--- 3. Апріорні ймовірності ---")
print(f"P(Yes) = {p_yes:.4f}, P(No) = {p_no:.4f}")


# 4. Прогнозування (Завдання: Outlook = Rain, Humidity = High, Wind = Weak)
input_conditions = {
    "Outlook": "Rain", 
    "Humidity": "High", 
    "Wind": "Weak"
}

print("\n\n=== 4. Прогноз для Outlook=Rain, Humidity=High, Wind=Weak ===")

P_Yes_Numerator = p_yes
P_No_Numerator = p_no

print("\nМножники ймовірностей (Likelihoods):")
for feature, value in input_conditions.items():
    P_Yes_Likelihood = likelihood[feature].loc[value, "P(значення | Yes)"]
    P_Yes_Numerator *= P_Yes_Likelihood
    
    P_No_Likelihood = likelihood[feature].loc[value, "P(значення | No)"]
    P_No_Numerator *= P_No_Likelihood
    
    print(f"P({value} | Yes) = {P_Yes_Likelihood:.4f} | P({value} | No) = {P_No_Likelihood:.4f}")


denominator = P_Yes_Numerator + P_No_Numerator

P_Yes_final = P_Yes_Numerator / denominator
P_No_final = P_No_Numerator / denominator
    
prediction = "Yes" if P_Yes_final > P_No_final else "No"

print(f"\nЧисельник P(Yes|E) = P(E|Yes) * P(Yes) = {P_Yes_Numerator:.6f}")
print(f"Чисельник P(No|E) = P(E|No) * P(No) = {P_No_Numerator:.6f}")

print(f"\n--- 5. Апостеріорні ймовірності та прогноз ---")
print(f"P(Yes|E) = {P_Yes_Numerator:.6f} / {denominator:.6f} = {P_Yes_final:.4f}")
print(f"P(No|E) = {P_No_Numerator:.6f} / {denominator:.6f} = {P_No_final:.4f}")
print(f"\nМодель передбачає, що матч: {prediction}")