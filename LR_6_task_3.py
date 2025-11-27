import pandas as pd

# 1. Створення набору даних (з Завдання 2)
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(data)
TARGET = "Play"
FEATURES = ["Outlook", "Humidity", "Wind"]

# 2. Обчислення таблиць правдоподібності (LIKELIHOODS)
likelihood = {}
for feature in FEATURES:
    freq_table = pd.crosstab(df[feature], df[TARGET])
    p_yes_sum = freq_table["Yes"].sum()
    p_no_sum = freq_table["No"].sum()
    
    p_yes_like = (freq_table["Yes"] / p_yes_sum)
    p_no_like = (freq_table["No"] / p_no_sum)
    
    likelihood[feature] = pd.DataFrame({
        "P(значення | Yes)": p_yes_like,
        "P(значення | No)": p_no_like
    })

# 3. Апріорні ймовірності
p_yes = (df[TARGET] == "Yes").mean()
p_no = 1 - p_yes

# 4. Умови для прогнозування (Варіант 6)
input_conditions = {
    "Outlook": "Overcast", 
    "Humidity": "High", 
    "Wind": "Weak"
}

# 5. Прогнозування (Чисельники)
P_Yes_Numerator = p_yes
P_No_Numerator = p_no

for feature, value in input_conditions.items():
    P_Yes_Likelihood = likelihood[feature].loc[value, "P(значення | Yes)"]
    P_Yes_Numerator *= P_Yes_Likelihood
    
    P_No_Likelihood = likelihood[feature].loc[value, "P(значення | No)"]
    P_No_Numerator *= P_No_Likelihood
    
denominator = P_Yes_Numerator + P_No_Numerator

# 6. Фінальні апостеріорні ймовірності
if denominator == 0 and P_Yes_Numerator > 0:
    P_Yes_final = 1.0
    P_No_final = 0.0
else:
    P_Yes_final = P_Yes_Numerator / denominator
    P_No_final = P_No_Numerator / denominator
    
prediction = "Yes" if P_Yes_final > P_No_final else "No"

# 7. Формування мінімального виводу
print("--- Вихідні дані ---")
print(f"Умова прогнозу: Outlook={input_conditions['Outlook']}, Humidity={input_conditions['Humidity']}, Wind={input_conditions['Wind']}")

print("\n--- Апостеріорна ймовірність та прогноз ---")
print(f"P(Yes | E) (Гра відбудеться): {P_Yes_final:.4f}")
print(f"P(No | E) (Гра не відбудеться): {P_No_final:.4f}")
print(f"Прогноз моделі: {prediction}")