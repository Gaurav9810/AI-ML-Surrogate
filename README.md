# AI/ML Surrogate for Binary Distillation

## Prepared by:
Gaurav Kumar

This project was created for the Autumn Internship screening task in AI/ML Surrogate Modeling.

### **What's This Project About?**

The main goal was to see if I could replace a slow, complex chemical engineering simulation (for an Ethanol-Water distillation column) with a super-fast and accurate machine learning model. Instead of waiting for the simulation to run, this model can instantly predict two key outputs:

* **Distillate Purity ($x_D$)**: How pure the ethanol is in the final product.
* **Reboiler Duty ($Q_R$)**: How much energy the column needs to run.

I compared three different ML models to find the best one and made sure the final model wasn't just accurate, but also made sense from a physics and engineering perspective.

**Tech Stack:** `Python`, `Pandas`, `Scikit-learn`, `XGBoost`, `Matplotlib`

---

##  How to Get it Running

Follow these steps to set up and run the project on your machine.

## 1. Check Your Folder Structure

First, make sure your project folder is set up exactly like this. The script needs this structure to find the data file.

AI_Distillation/
├── data/
│   └── distill_data.csv
├── results/           
├── src/
│   └── train_and_evaluate.py
├── requirements.txt
└── README.md
## 2. Setup a Virtual Environment (Recommended)

Open a terminal or command prompt in the `AI_Distillation` root folder and run:


# Create a virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

3. Install Dependencies
pip install -r requirements.txt

4. Run the Main Script
python src/train_and_evaluate.py