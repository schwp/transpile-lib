def build_linear_model():
    import pandas as pd 
    from sklearn.linear_model import LinearRegression
    import joblib
    df = pd.read_csv('../data/houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, "./linear_regression.joblib")

def build_logistic_model():
    import pandas as pd 
    from sklearn.linear_model import LogisticRegression
    import joblib
    df = pd.read_csv('../data/houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    price_median = df['price'].median()
    y = (df['price'] > price_median).astype(int)
    model = LogisticRegression()
    model.fit(X, y)
    joblib.dump(model, "./logistic_regression.joblib")
    
build_linear_model()
build_logistic_model()
