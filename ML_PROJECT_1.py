import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("\n1. LOAD THE DATA")
df = pd.read_csv("student_performance.csv")
department_info = pd.read_csv("department_info.csv")

print("First five rows")
print(df.head())

print("Last five rows")
print(df.tail())

print("Dataset information")
df.info()

print("Basic statistics")
print(df.describe())

print("Dataset shape")
print(df.shape)

print("\n" * 5 + "2. CHECK THE DATA")
print("Missing values before cleaning")
missing_before = df.isnull().sum()
print(missing_before)

print("Duplicate rows")
print(df.duplicated().sum())

print("Gender values before cleaning")
print(df["Gender"].value_counts(dropna=False))

print("\n" * 5 + "3. CLEAN THE DATA")
df = df.drop_duplicates()
df["Gender"] = df["Gender"].str.strip().str.title()

df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Attendance_Pct"] = df["Attendance_Pct"].fillna(df["Attendance_Pct"].median())
df["Study_Hours_Per_Week"] = df["Study_Hours_Per_Week"].fillna(df["Study_Hours_Per_Week"].median())
df["Parental_Education"] = df["Parental_Education"].fillna(df["Parental_Education"].mode()[0])
df["Extracurricular"] = df["Extracurricular"].fillna(df["Extracurricular"].mode()[0])

subjects = ["Math", "Python", "Statistics", "DBMS", "English"]

for subject in subjects:
    df[subject] = df[subject].fillna(df[subject].median())

study_q1 = df["Study_Hours_Per_Week"].quantile(0.25)
study_q3 = df["Study_Hours_Per_Week"].quantile(0.75)
study_iqr = study_q3 - study_q1
study_low = study_q1 - 1.5 * study_iqr
study_high = study_q3 + 1.5 * study_iqr
study_outliers = ((df["Study_Hours_Per_Week"] < study_low) | (df["Study_Hours_Per_Week"] > study_high)).sum()
df["Study_Hours_Per_Week"] = np.where(df["Study_Hours_Per_Week"] < study_low, study_low, df["Study_Hours_Per_Week"])
df["Study_Hours_Per_Week"] = np.where(df["Study_Hours_Per_Week"] > study_high, study_high, df["Study_Hours_Per_Week"])

statistics_q1 = df["Statistics"].quantile(0.25)
statistics_q3 = df["Statistics"].quantile(0.75)
statistics_iqr = statistics_q3 - statistics_q1
statistics_low = statistics_q1 - 1.5 * statistics_iqr
statistics_high = statistics_q3 + 1.5 * statistics_iqr
statistics_outliers = ((df["Statistics"] < statistics_low) | (df["Statistics"] > statistics_high)).sum()
df["Statistics"] = np.where(df["Statistics"] < statistics_low, statistics_low, df["Statistics"])
df["Statistics"] = np.where(df["Statistics"] > statistics_high, statistics_high, df["Statistics"])

df["Exam_Date"] = pd.to_datetime(df["Exam_Date"], format="%d-%m-%Y", errors="coerce")
df["Exam_Date"] = df["Exam_Date"].fillna(df["Exam_Date"].mode()[0])

print("Rows after removing duplicates")
print(df.shape[0])
print("Study hour outliers corrected")
print(study_outliers)
print("Statistics mark outliers corrected")
print(statistics_outliers)

print("Missing values after cleaning")
missing_after = df.isnull().sum()
print(missing_after)

missing_report = pd.DataFrame({"Before_Cleaning": missing_before, "After_Cleaning": missing_after})
missing_report.to_csv("missing_values_report.csv")

print("\n" * 5 + "4. ADD STUDENT RESULTS")
df["Total"] = df[subjects].sum(axis=1)
df["Average"] = df[subjects].mean(axis=1)
df["Grade"] = np.where(df["Average"] >= 75, "A", np.where(df["Average"] >= 60, "B", np.where(df["Average"] >= 40, "C", "D")))
df["Result"] = np.where(df["Average"] >= 40, "Pass", "Fail")

df = pd.merge(df, department_info, on="Department", how="left")
df.to_csv("cleaned_students.csv", index=False)

print("Top ten students")
print(df.sort_values("Average", ascending=False).head(10)[["Student_ID", "Name", "Department", "Average", "Grade"]])

print("Average marks by department")
print(df.groupby("Department")["Average"].mean())

print("Average marks by section")
print(df.groupby("Section")["Average"].mean())

print("Average marks by gender")
print(df.groupby("Gender")["Average"].mean())

print("Department details after merge")
print(df[["Department", "HOD", "Block"]].drop_duplicates())

print("\n" * 5 + "5. NUMPY")
marks_array = np.array(df[subjects])
print("Array shape")
print(marks_array.shape)
print("Array dimensions")
print(marks_array.ndim)

marks_reshaped = marks_array.reshape(df.shape[0], 5)
print("Reshaped array")
print(marks_reshaped.shape)

print("Subject average")
print(np.mean(marks_array, axis=0))

print("Highest mark in each subject")
print(np.max(marks_array, axis=0))

print("Lowest mark in each subject")
print(np.min(marks_array, axis=0))

marks_with_grace = np.minimum(marks_array + 5, 100)
print("First five rows after adding five grace marks")
print(marks_with_grace[:5])

print("\n" * 5 + "6. EDA AND STATISTICS")
print("Unique values in each column")
print(df.nunique())

print("Mean average mark")
print(df["Average"].mean())

print("Median average mark")
print(df["Average"].median())

print("Mode average mark")
print(df["Average"].mode()[0])

print("Variance of average marks")
print(df["Average"].var())

print("Standard deviation of average marks")
print(df["Average"].std())

print("Percentiles of average marks")
print(df["Average"].quantile([0.25, 0.50, 0.75, 0.90]))

print("Correlation")
correlation = df[["Study_Hours_Per_Week", "Attendance_Pct", "Average"]].corr()
print(correlation)

print("Covariance")
print(df[["Study_Hours_Per_Week", "Attendance_Pct", "Average"]].cov())

print("Average based on internet access")
internet_average = df.groupby("Internet_Access")["Average"].mean()
print(internet_average)

print("Students who need attention")
at_risk = df[(df["Average"] < 40) | (df["Attendance_Pct"] < 65)]
print(at_risk[["Student_ID", "Name", "Average", "Attendance_Pct"]])
print("Number of students who need attention")
print(at_risk.shape[0])

print("Average marks in each subject")
subject_average = df[subjects].mean()
print(subject_average)

print("\n" * 5 + "7. CREATE THE DASHBOARD")
department_average = df.groupby("Department")["Average"].mean()
grade_count = df["Grade"].value_counts()
date_average = df.groupby("Exam_Date")["Average"].mean().sort_index()

plt.figure(figsize=(16, 10))

plt.subplot(2, 3, 1)
department_average.plot(kind="bar")
plt.title("Average Marks by Department")
plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.xticks(rotation=30)

plt.subplot(2, 3, 2)
plt.hist(df["Average"], bins=10)
plt.title("Average Marks Distribution")
plt.xlabel("Average Marks")
plt.ylabel("Number of Students")

plt.subplot(2, 3, 3)
plt.scatter(df["Study_Hours_Per_Week"], df["Average"])
plt.title("Study Hours and Average Marks")
plt.xlabel("Study Hours Per Week")
plt.ylabel("Average Marks")

plt.subplot(2, 3, 4)
df[subjects].plot(kind="box", ax=plt.gca())
plt.title("Marks by Subject")
plt.ylabel("Marks")

plt.subplot(2, 3, 5)
grade_count.plot(kind="pie", autopct="%1.1f%%")
plt.title("Grade Distribution")
plt.ylabel("")

plt.subplot(2, 3, 6)
date_average.plot(kind="line", marker="o")
plt.title("Average Marks by Exam Date")
plt.xlabel("Exam Date")
plt.ylabel("Average Marks")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("dashboard.png", dpi=200)
plt.show()

print("\n" * 5 + "8. SAVE THE SUMMARY")
best_department = department_average.idxmax()
weakest_subject = subject_average.idxmin()
best_subject = subject_average.idxmax()
study_correlation = correlation.loc["Study_Hours_Per_Week", "Average"]
attendance_correlation = correlation.loc["Attendance_Pct", "Average"]
internet_difference = internet_average.max() - internet_average.min()

summary = pd.DataFrame({
    "Item": ["Total students", "Best department", "Best subject", "Weakest subject", "Study hours correlation", "Attendance correlation", "Students needing attention"],
    "Value": [df.shape[0], best_department, best_subject, weakest_subject, study_correlation, attendance_correlation, at_risk.shape[0]]
})
summary.to_json("summary.json", orient="records", indent=4)

report = open("five_insights_report.md", "w", encoding="utf-8")
report.write("# Student Performance Analyzer - Five Insights\n\n")
report.write("Students analyzed: " + str(df.shape[0]) + "\n\n")
report.write("1. **Study hours and marks:** The correlation is " + str(round(study_correlation, 3)) + ". Students who study more generally show higher average marks in this dataset.\n\n")
report.write("2. **Attendance and marks:** The correlation is " + str(round(attendance_correlation, 3)) + ". Attendance has a positive relationship with average marks.\n\n")
report.write("3. **Best department:** " + str(best_department) + " has the highest average mark of " + str(round(department_average.max(), 2)) + ".\n\n")
report.write("4. **Subject performance:** " + str(weakest_subject) + " has the lowest average mark of " + str(round(subject_average.min(), 2)) + ". " + str(best_subject) + " has the highest subject average.\n\n")
report.write("5. **Students needing attention:** " + str(at_risk.shape[0]) + " students have an average below 40 or attendance below 65 percent.\n\n")
report.write("**Data cleaning:** Removed duplicate rows, filled missing values, corrected gender labels, changed exam dates to dates, and used the IQR method to cap unusual study-hour and Statistics values. Department details were added by merging the department file.\n\n")
report.write("**Note:** Correlation shows a relationship. It does not prove that one factor causes another.\n")
report.close()

print("Cleaned data saved as cleaned_students.csv")
print("Dashboard saved as dashboard.png")
print("Summary saved as summary.json")
print("Five insights saved as five_insights_report.md")
print("Project completed")
