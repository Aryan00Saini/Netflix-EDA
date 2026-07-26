# Netflix Exploratory Data Analysis (EDA)

![Netflix EDA Header Banner](images/movies_vs_tvshows.png)

A comprehensive, beginner-friendly Exploratory Data Analysis (EDA) project built with Python, Pandas, Matplotlib, and Seaborn. This project explores the official Kaggle Netflix Movies and TV Shows dataset to uncover trends, growth patterns, ratings distributions, top content-producing countries, genres, and correlation metrics.

---

## 📌 Problem Statement
Streaming platforms produce and acquire thousands of titles annually. The objective of this project is to analyze Netflix's Movies and TV Shows dataset using statistical methods and dynamic data visualizations to identify content trends, release patterns, dominant genres, active producing nations, and audience rating distributions.

---

## 📊 Dataset Overview
- **Source**: Kaggle Netflix Movies and TV Shows Dataset (`netflix_titles.csv`)
- **Total Records**: 7,787 rows
- **Attributes**: 12 columns (`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`)

---

## 🛠️ Technologies Used
- **Language**: Python 3.9+
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Development Environment**: VS Code, Jupyter Notebook

---

## 📁 Project Directory Structure
```text
Netflix-EDA/
│
├── data/
│   ├── netflix_titles.csv       # Raw Kaggle Dataset
│   └── netflix_cleaned.csv      # Exported Cleaned Dataset
│
├── images/
│   ├── movies_vs_tvshows.png    # Bar Chart: Movies vs TV Shows Count
│   ├── release_year.png         # Line Chart: Title Release Trend (1970 - Present)
│   ├── top_countries.png        # Bar Chart: Top 10 Producing Nations
│   ├── top_directors.png        # Bar Chart: Top 10 Prolific Directors
│   ├── ratings.png              # Count Plot: Content Rating Distribution
│   ├── genres.png               # Bar Chart: Top 10 Listed Genres
│   ├── heatmap.png              # Correlation Matrix Heatmap
│   └── content_growth.png       # Line Chart: Platform Content Growth Over Time
│
├── notebook/
│   └── Netflix_EDA.ipynb        # Interactive Jupyter Notebook
│
├── src/
│   └── eda.py                   # Main Executable Python Script
│
├── requirements.txt             # Python Package Dependencies
├── README.md                    # Project Documentation & Insights
└── .gitignore                   # Version Control Exclusions
```

---

## 🔍 EDA Workflow & Steps
1. **Data Loading & Inspection**: Read CSV dataset into a Pandas DataFrame; view `head()`, `tail()`, shape, data types, and summary statistics.
2. **Missing Value Handling**: Identify null values across columns and impute appropriately (`director` -> `'Unknown'`, `cast` -> `'Unknown'`, `country` -> `'Unknown'`, `rating` -> Mode).
3. **Duplicate Record Checks**: Detect and eliminate duplicate entries.
4. **Feature Engineering**: Parse `date_added` into `year_added` and `month_added`; extract numeric movie durations in minutes.
5. **Statistical Analysis & Visualization**: Generate 8 targeted plots and record observations for each feature.
6. **Data Export**: Save cleaned dataset into `data/netflix_cleaned.csv`.

---

## 📈 Visualizations & Observations

### 1. Movies vs TV Shows Count Plot
![Movies vs TV Shows](images/movies_vs_tvshows.png)
- **Observation**: Movies account for **69.1%** (5,377 titles) of the catalog, while TV Shows comprise **30.9%** (2,400 titles). Movies outnumber TV shows by roughly 2.3 to 1.

---

### 2. Title Release Year Trend
![Release Year Trend](images/release_year.png)
- **Observation**: Content releases experienced exponential growth starting around 2010, peaking in **2018** with **1,120 titles**, showcasing Netflix's push for modern digital releases.

---

### 3. Top 10 Content Producing Countries
![Top Countries](images/top_countries.png)
- **Observation**: The **United States** leads global production with **3,290 titles**, followed by **India** (**990 titles**) and the **United Kingdom** (**721 titles**).

---

### 4. Top 10 Directors with Most Titles
![Top Directors](images/top_directors.png)
- **Observation**: **Jan Suter** leads with **21 titles**, closely followed by **Raúl Campos** (**18 titles**) and **Marcus Raboy** (**16 titles**). Directors on this list mostly specialize in stand-up comedy and international films.

---

### 5. Content Rating Distribution
![Rating Distribution](images/ratings.png)
- **Observation**: **TV-MA** (Mature Audience) is the most frequent rating (**2,868 titles**), followed by **TV-14** (**1,928 titles**) and **R** (**663 titles**), proving Netflix heavily targets adults and young adults.

---

### 6. Top 10 Most Common Genres
![Top Genres](images/genres.png)
- **Observation**: **International Movies** (**2,437 titles**) and **Dramas** (**2,106 titles**) top the catalog, followed by **Comedies** (**1,674 titles**) and **Documentaries** (**842 titles**).

---

### 7. Netflix Content Addition Growth Over Time
![Content Growth Over Time](images/content_growth.png)
- **Observation**: Catalog additions accelerated between **2016 and 2019**. Movie additions peaked in 2019, whereas TV Show additions have maintained steady year-over-year additions.

---

### 8. Correlation Matrix Heatmap
![Correlation Heatmap](images/heatmap.png)
- **Observation**: Low correlation exists between `release_year`, `year_added`, and `duration_num`, confirming these metrics act as independent variables.

---

## 💡 Key Insights (Summary of Findings)
1. **Movie Dominance**: Nearly 7 out of 10 titles on Netflix are feature-length films.
2. **US & India Market Lead**: The US and India together contribute over 50% of the entire Netflix library.
3. **Adult & Mature Audience Alignment**: Over 60% of total titles carry `TV-MA` or `TV-14` rating certificates.
4. **Global Diversification**: International Movies and TV Shows form the largest genre category, highlighting Netflix's worldwide expansion strategy.
5. **Peak Expansion Era**: 2016–2019 represented Netflix's fastest acquisition period.
6. **Independent Runtimes**: Movie duration averages around 90–100 minutes consistently across decades.
7. **Stand-Up & Documentaries Trend**: Prolific directors on Netflix are frequently creators of stand-up comedy specials and documentary series.
8. **Balanced Content Strategy**: While movie additions spiked prior to 2020, original TV series additions have grown to form a higher percentage of new releases.
9. **Minimal Missing Data**: Core identifiers (`title`, `release_year`, `type`) have 100% completeness.
10. **Clean Data Foundation**: Removing non-informative missing values provides a reliable substrate for downstream machine learning tasks (e.g. content recommendation systems).

---

## 🎯 Results & Future Scope
This EDA project establishes a clean baseline understanding of Netflix's catalog structure. 
- **Future Enhancements**:
  1. Build a Content-Based Recommendation System using `listed_in`, `cast`, `director`, and `description` (TF-IDF + Cosine Similarity).
  2. Perform Sentiment Analysis on movie descriptions.
  3. Predict content ratings using Classification algorithms.

---

## 🚀 How to Run the Project

### 1. Prerequisites & Installation
Ensure you have Python installed on your system. Open terminal or command prompt and run:

```bash
# Clone or open project directory
cd c:\Projects\EDA

# Install required dependencies
pip install -r requirements.txt
```

### 2. Running in VS Code
1. Open VS Code: `code .`
2. Open terminal inside VS Code (`Ctrl + ~`).
3. To run the automated Python script:
   ```bash
   python src/eda.py
   ```
4. To run the interactive notebook:
   - Open `notebook/Netflix_EDA.ipynb` in VS Code.
   - Select your Python Kernel at the top right.
   - Click **Run All** cells.

---

## 📤 Git Commands to Upload to GitHub

Follow these standard commands to initialize git and push to GitHub:

```bash
# 1. Initialize Git repository
git init

# 2. Add files to staging area
git add .

# 3. Commit changes
git commit -m "Initial commit: Complete Netflix EDA project with visualizations and notebook"

# 4. Set main branch name
git branch -M main

# 5. Add remote GitHub repository (replace with your repo URL)
git remote add origin https://github.com/YOUR_USERNAME/Netflix-EDA.git

# 6. Push code to GitHub
git push -u origin main
```

---

## 📸 Suggested Screenshots for GitHub Repository README
When displaying this repository on GitHub, feature these 4 key screenshots for maximum visual impact:
1. **`images/movies_vs_tvshows.png`**: Highlights the core Movies vs TV Shows ratio.
2. **`images/content_growth.png`**: Displays platform growth trajectory over time.
3. **`images/top_countries.png`**: Displays geographic breakdown of content.
4. **`images/heatmap.png`**: Shows correlation analysis between numerical features.

---

