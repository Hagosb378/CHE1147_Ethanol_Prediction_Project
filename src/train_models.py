from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

def build_models():
    """
    Create and return a dictionary of machine learning models used in the project.
    This includes linear, tree-based, boosting, and stacked ensemble models.
    """
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(),
        "Gradient Boosting": GradientBoostingRegressor(),
        "XGBoost": XGBRegressor(),
        "Stacking Ensemble": StackingRegressor(
            estimators=[
                ('lr', LinearRegression()),
                ('rf', RandomForestRegressor()),
                ('gb', GradientBoostingRegressor())
            ],
            final_estimator=LinearRegression()
        )
    }
    return models