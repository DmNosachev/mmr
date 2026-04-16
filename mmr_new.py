import pandas as pd
import seaborn as sns
import numpy as np
import scipy.stats as stats
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm




# 1. mort_df — данные о смертности от CDC
mort_df = pd.read_csv('mort.csv', usecols=['Residence State', 'Year', 'Deaths'])

mort_df['Year'] = pd.to_numeric(mort_df['Year'], errors='coerce')
mort_df = mort_df.dropna(subset=['Year'])
mort_df = mort_df[(mort_df['Year'] >= 2018) & (mort_df['Year'] <= 2024)]
mort_df['Year'] = mort_df['Year'].astype(int)

mort_df = mort_df.rename(columns={'Residence State': 'State'})

# Создание трёх копий датафрейма с разными заменами значений 'Suppressed'
mort_df_low = mort_df.copy()
mort_df_mid = mort_df.copy()
mort_df_high = mort_df.copy()

# Подстановки в 'Suppressed'
mort_df_low['Deaths'] = mort_df_low['Deaths'].replace('Suppressed', 1)
mort_df_low['Deaths'] = pd.to_numeric(mort_df_low['Deaths'], errors='coerce')

mort_df_mid['Deaths'] = mort_df_mid['Deaths'].replace('Suppressed', 5)
mort_df_mid['Deaths'] = pd.to_numeric(mort_df_mid['Deaths'], errors='coerce')

mort_df_high['Deaths'] = mort_df_high['Deaths'].replace('Suppressed', 9)
mort_df_high['Deaths'] = pd.to_numeric(mort_df_high['Deaths'], errors='coerce')


# 2. natality_df — данные о рождаемости от CDC
natality_df = pd.read_csv('natality.csv', usecols=['State of Residence', 'Year', 'Births'])

natality_df['Year'] = pd.to_numeric(natality_df['Year'], errors='coerce')
natality_df = natality_df.dropna(subset=['Year'])
natality_df = natality_df[(natality_df['Year'] >= 2018) & (natality_df['Year'] <= 2024)]
natality_df['Year'] = natality_df['Year'].astype(int)

natality_df = natality_df.rename(columns={'State of Residence': 'State'})

# 3. Переименование колонок 'Deaths' и объединение датафреймов
mort_df_low = mort_df_low.rename(columns={'Deaths': 'Deaths_low'})
mort_df_mid = mort_df_mid.rename(columns={'Deaths': 'Deaths_mid'})
mort_df_high = mort_df_high.rename(columns={'Deaths': 'Deaths_high'})

# Объединение датафреймов по колонкам 'State' и 'Year'
merged_df = mort_df_low.merge(mort_df_mid[['State', 'Year', 'Deaths_mid']], on=['State', 'Year'], how='outer')
merged_df = merged_df.merge(mort_df_high[['State', 'Year', 'Deaths_high']], on=['State', 'Year'], how='outer')
merged_df = merged_df.merge(natality_df[['State', 'Year', 'Births']], on=['State', 'Year'], how='outer')

# 4. Добавление колонок MMR_low, MMR_mid, MMR_high
merged_df['MMR_low'] = (merged_df['Deaths_low'] / merged_df['Births']) * 100000
merged_df['MMR_mid'] = (merged_df['Deaths_mid'] / merged_df['Births']) * 100000
merged_df['MMR_high'] = (merged_df['Deaths_high'] / merged_df['Births']) * 100000

merged_df['MMR_low'] = merged_df['MMR_low'].astype(float)
merged_df['MMR_mid'] = merged_df['MMR_mid'].astype(float)
merged_df['MMR_high'] = merged_df['MMR_high'].astype(float)

print(merged_df.head())


# год введения первой волны запретов по штатам:
abortion_ban_data = {
   'Alabama': 2019,
   'Arkansas': 2019,
   'Georgia': 2019,
   'Iowa': 2018,
   'Idaho': 2020,
   'Kentucky': 2019,
   'Louisiana': 2019,
   'Missouri': 2019,
   'Mississippi': 2019,
   'Ohio': 2019,
   'Oklahoma': 2021,
   'South Carolina': 2021,
   'Tennessee': 2019,
   'Texas': 2021,
   'Utah': 2020
}


# Создаём датафрейм на основе данных о запрете
abortion_ban_df = pd.DataFrame(list(abortion_ban_data.items()), columns=['State', 'Ban_Year'])

# Объединяем основной датафрейм с данными о запрете
merged_df = merged_df.merge(abortion_ban_df, on='State', how='left')

# Инициализируем колонку 'Abortion ban' значением 0 (запрет не действует)
merged_df['Abortion ban'] = 0

# Заполняем значения в колонке 'Abortion ban' согласно условиям
# -1, если год непосредственно предшествует году введения запрета
merged_df.loc[
   (merged_df['Ban_Year'].notna()) & (merged_df['Year'] == merged_df['Ban_Year'] - 1),
   'Abortion ban'
] = -1

# 1, если год равен или больше года введения запрета
merged_df.loc[
   (merged_df['Ban_Year'].notna()) & (merged_df['Year'] >= merged_df['Ban_Year']),
   'Abortion ban'
] = 1

# Удаляем вспомогательную колонку 'Ban_Year', она больше не нужна
merged_df = merged_df.drop(columns=['Ban_Year'])

# Выводим результат
print(merged_df[['State', 'Year', 'Abortion ban']].head(10))


def calculate_ci(data, confidence=0.95):
   """
   Вычисляет доверительный интервал для среднего значения.
   
   Параметры:
   - data: массив данных;
   - confidence: уровень доверия (по умолчанию 95 %).
   
   Возвращает:
   - mean: среднее значение;
   - lower: нижняя граница доверительного интервала;
   - upper: верхняя граница доверительного интервала.
   """
   data = data.dropna()  # Удаляем NaN перед расчётами
   if len(data) == 0:
       return np.nan, np.nan, np.nan
   
   n = len(data)
   mean = np.mean(data)
   sem = stats.sem(data)  # Стандартная ошибка среднего
   
   # Критическое значение для t‑распределения
   t_crit = stats.t.ppf((1 + confidence) / 2, n - 1)
   
   margin = t_crit * sem
   lower = mean - margin
   upper = mean + margin
   
   return mean, lower, upper

# Создаём пустой список для хранения результатов
results = []

# Уникальные годы в данных
years = merged_df['Year'].unique()

# Для каждого года и каждого значения 'Abortion ban' вычисляем статистики
for year in years:
   for ban_status in [0, 1]:
       # Фильтруем данные по году и статусу запрета
       subset = merged_df[
           (merged_df['Year'] == year) &
           (merged_df['Abortion ban'] == ban_status)
       ]
       
       # Для каждой метрики MMR вычисляем среднее и доверительный интервал
       for mmr_col in ['MMR_low', 'MMR_mid', 'MMR_high']:
           mean, lower, upper = calculate_ci(subset[mmr_col])
           
           # Добавляем результат в список
           results.append({
               'Year': year,
               'Abortion_ban_status': ban_status,
               'MMR_type': mmr_col,
               'Mean_MMR': mean,
               'CI_lower': lower,
               'CI_upper': upper,
               'Sample_size': len(subset)  # Размер выборки для информации
           })

#  итоговый датафрейм из собранных результатов
summary_df = pd.DataFrame(results)

# Сортируем по году, статусу запрета и типу MMR для удобства чтения
summary_df = summary_df.sort_values(['Year', 'Abortion_ban_status', 'MMR_type']).reset_index(drop=True)

print(summary_df.head(20))


# *** График 1 ***
sns.set_style("whitegrid")

mmr_types = ['MMR_low', 'MMR_mid', 'MMR_high']
ban_status_labels = {0: 'Без запрета', 1: 'С запретом'}

# Перебираем типы MMR — для каждого создаём отдельный график и сохраняем в файл
for mmr_type in mmr_types:
    plt.figure(figsize=(12, 4))

    mmr_data = summary_df[summary_df['MMR_type'] == mmr_type]
    
    for ban_status in [0, 1]:
        if ban_status == 1:
            # Для группы «С запретом» берём данные только с 2019 года
            group_data = mmr_data[
                (mmr_data['Abortion_ban_status'] == ban_status) &
                (mmr_data['Year'] >= 2019)
            ].sort_values('Year')
        else:
            group_data = mmr_data[
                mmr_data['Abortion_ban_status'] == ban_status
            ].sort_values('Year')
        
        years = group_data['Year']
        means = group_data['Mean_MMR']
        lower_ci = group_data['CI_lower']
        upper_ci = group_data['CI_upper']
        
        plt.plot(
            years, means,
            marker='o',
            linewidth=2.5,
            label=f'{ban_status_labels[ban_status]}',
            alpha=0.9
        )
        
        # заливка для доверительного интервала (95 % CI)
        plt.fill_between(
            years, lower_ci, upper_ci,
            alpha=0.2,
            color=plt.gca().get_lines()[-1].get_color(),  # Цвет заливки совпадает с цветом линии
            #label=f'{ban_status_labels[ban_status]} (95% CI)'
        )
    
    #plt.title(f'{mmr_type.replace("_", " ").title()}\nДинамика по годам: сравнение групп с запретом (с 2019 г.) и без', fontsize=14, fontweight='bold')
    plt.ylabel('MMR', fontsize=12)
    plt.xlabel('Год', fontsize=12)
    
    plt.legend(loc='upper left', frameon=False)
    plt.grid(True, alpha=0.3)
    
    filename = f'{mmr_type.replace("_", "-")}_trend.svg'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    
    plt.close()

# *** График 2 ***

sns.set_style("whitegrid")

states_data = merged_df[merged_df['State'].isin(['California', 'Texas'])][['State', 'Year', 'MMR_mid']].copy()

states_data = states_data.sort_values(['State', 'Year'])

plt.figure(figsize=(12, 4))

sns.lineplot(
   data=states_data,
   x='Year',
   y='MMR_mid',
   hue='State',
   marker='o',
   linewidth=2.5,
   palette='Set1'
)

# plt.title('Динамика MMR_mid по годам: California vs Texas', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Год', fontsize=12)
plt.ylabel('MMR_mid', fontsize=12)

plt.legend(title='Штат', title_fontsize=12, fontsize=11, loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()


plt.savefig('california_vs_texas_mmr_mid_trend.svg', dpi=300, bbox_inches='tight')
plt.show()


# Данные по разнице MMR Калифорния-Техас

pivot_data = states_data.pivot(index='Year', columns='State', values='MMR_mid')

pivot_data.columns = ['California_MMR_mid', 'Texas_MMR_mid']

pivot_data = pivot_data.sort_index()
pivot_data['Difference_MMR_mid'] = pivot_data['Texas_MMR_mid'] - pivot_data['California_MMR_mid']

pivot_data = pivot_data.reset_index()

print(pivot_data)

pivot_data.to_csv('california_vs_texas_mmr_mid.csv', index=False)