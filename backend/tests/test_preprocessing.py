import pandas as pd
from app.ml.preprocessing import clean_and_select_features, fit_scaler
def test_selection_cleaning_and_scaling():
    df=pd.DataFrame({"employee_id":[1,1,2,3],"tasks":[2,2,None,4],"quality":[5,5,5,8],"rating":["Low","Low","Low","High"]})
    cleaned,X,features,removed,_=clean_and_select_features(df)
    assert len(cleaned)==3 and features==["tasks","quality"] and "employee_id" in removed
    _,scaled=fit_scaler(X); assert scaled.shape==(3,2)
