from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")
    from sklearn.ensemble import GradientBoostingClassifier

app = Flask(__name__, static_folder='static')
CORS(app, resources={r"/*": {"origins": "*"}})

# Global variables
model_rf = None
model_gb = None
scaler = None
feature_columns = None
encoders = {}
df_original = None
df_predictions = None
shap_values_global = None
explainer_global = None
X_feature_names = None


def safe_feature_value(value):
    """Safely convert a feature value to a JSON-serializable type."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return str(value)


def train_model():
    """Train ensemble model on e-commerce dataset with SHAP explanations"""
    global model_rf, model_gb, scaler, feature_columns, encoders, df_original, df_predictions
    global shap_values_global, explainer_global, X_feature_names

    print("="*70)
    print("TRAINING E-COMMERCE CHURN PREDICTION MODEL WITH SHAP")
    print("="*70)

    # Load dataset
    try:
        df = pd.read_excel('E Commerce Dataset.xlsx', sheet_name='E Comm')
        print("\n✓ Dataset loaded from Excel file")
    except:
        try:
            df = pd.read_csv('E Commerce Dataset.csv')
            print("\n✓ Dataset loaded from CSV file")
        except:
            print("\n✗ ERROR: Dataset not found!")
            print("Please download from: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction")
            exit(1)

    print(f"Dataset shape: {df.shape}")

    df_original = df.copy()

    if 'CustomerID' in df.columns:
        df = df.drop('CustomerID', axis=1)

    df = df.dropna().reset_index(drop=True)

    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')

    df_encoded = df.copy()

    for col in categorical_cols:
        encoders[col] = LabelEncoder()
        df_encoded[col] = encoders[col].fit_transform(df[col])

    if df_encoded['Churn'].dtype == 'object':
        df_encoded['Churn'] = df_encoded['Churn'].map({'Yes': 1, 'No': 0, 1: 1, 0: 0})
    df_encoded['Churn'] = df_encoded['Churn'].astype(int)

    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    feature_columns = X.columns.tolist()
    X_feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train Random Forest
    print("\n[1/3] Training Random Forest...")
    model_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model_rf.fit(X_train_scaled, y_train)
    rf_score = model_rf.score(scaler.transform(X_test), y_test)
    print(f"✓ Random Forest Accuracy: {rf_score:.4f}")

    # Train XGBoost or Gradient Boosting
    if XGBOOST_AVAILABLE:
        print("\n[2/3] Training XGBoost...")
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        model_gb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric='logloss',
            n_jobs=-1
        )
        model_gb.fit(X_train_scaled, y_train)
        gb_score = model_gb.score(scaler.transform(X_test), y_test)
        print(f"✓ XGBoost Accuracy: {gb_score:.4f}")
    else:
        print("\n[2/3] Training Gradient Boosting...")
        model_gb = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        model_gb.fit(X_train_scaled, y_train)
        gb_score = model_gb.score(scaler.transform(X_test), y_test)
        print(f"✓ Gradient Boosting Accuracy: {gb_score:.4f}")

    # Make predictions
    X_all_scaled = scaler.transform(X)
    rf_proba = model_rf.predict_proba(X_all_scaled)[:, 1]
    gb_proba = model_gb.predict_proba(X_all_scaled)[:, 1]
    ensemble_proba = 0.5 * rf_proba + 0.5 * gb_proba
    ensemble_pred = (ensemble_proba >= 0.5).astype(int)

    # Calculate SHAP values
    print("\n[3/3] Calculating SHAP values for explainability...")
    explainer_global = shap.TreeExplainer(model_rf)
    shap_values = explainer_global.shap_values(X_all_scaled)

    # FIX: Handle all SHAP output formats
    # Older SHAP returns list of arrays [class_0, class_1]
    # Newer SHAP returns 3D array (n_samples, n_features, n_classes)
    if isinstance(shap_values, list):
        shap_values_global = shap_values[1]          # class 1 = churn
    else:
        shap_values_global = shap_values

    if shap_values_global.ndim == 3:
        shap_values_global = shap_values_global[:, :, 1]  # slice churn class

    print(f"✓ SHAP values shape: {shap_values_global.shape}")
    print(f"✓ SHAP values calculated for {len(shap_values_global)} customers")

    # Create predictions dataframe — use ORIGINAL (pre-encoded) df so string
    # columns like PreferedOrderCat are preserved for display
    df_predictions = df.copy()

    if 'CustomerID' in df_original.columns:
        original_indices = df.index
        df_predictions['CustomerID'] = df_original.loc[original_indices, 'CustomerID'].values
    else:
        df_predictions['CustomerID'] = [f'CUST{str(i).zfill(5)}' for i in range(len(df_predictions))]

    df_predictions['CustomerID'] = df_predictions['CustomerID'].astype(str)
    df_predictions['PredictedChurn'] = ensemble_pred
    df_predictions['ChurnProbability'] = ensemble_proba
    df_predictions['ActualChurn'] = df_encoded['Churn'].values
    df_predictions['RF_Probability'] = rf_proba
    df_predictions['GB_Probability'] = gb_proba
    df_predictions['RiskLevel'] = pd.cut(
        df_predictions['ChurnProbability'],
        bins=[0, 0.3, 0.7, 1.0],
        labels=['Low', 'Medium', 'High']
    )

    # Reset index to ensure alignment with shap_values_global
    df_predictions = df_predictions.reset_index(drop=True)

    print(f"\n✓ Model trained successfully!")
    print(f"Total customers: {len(df_predictions)}")
    print(f"Predicted churn: {(ensemble_pred == 1).sum()}")
    print(f"High risk: {(df_predictions['RiskLevel'] == 'High').sum()}")


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/customers', methods=['GET'])
def get_customers():
    """Get all customers with predictions"""
    try:
        risk_level = request.args.get('risk_level', None)
        predicted_churn = request.args.get('predicted_churn', None)

        df_filtered = df_predictions.copy()

        if risk_level and risk_level != 'all':
            df_filtered = df_filtered[df_filtered['RiskLevel'] == risk_level]

        if predicted_churn and predicted_churn != 'all':
            df_filtered = df_filtered[df_filtered['PredictedChurn'] == int(predicted_churn)]

        customers = df_filtered.to_dict('records')

        for customer in customers:
            customer['ChurnProbability'] = float(customer['ChurnProbability'])
            customer['RF_Probability'] = float(customer['RF_Probability'])
            customer['GB_Probability'] = float(customer['GB_Probability'])
            customer['PredictedChurn'] = int(customer['PredictedChurn'])
            customer['ActualChurn'] = int(customer['ActualChurn'])
            customer['RiskLevel'] = str(customer.get('RiskLevel', ''))
            for key, value in customer.items():
                if value is None:
                    customer[key] = None
                elif np.isscalar(value) and pd.isna(value):
                    customer[key] = None

        return jsonify({
            'total': len(customers),
            'customers': customers
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/customer/<customer_id>', methods=['GET'])
def get_customer(customer_id):
    """Get specific customer details with SHAP explanation"""
    try:
        customer_id = str(customer_id)

        customer_row = df_predictions[df_predictions['CustomerID'] == customer_id]

        if customer_row.empty:
            return jsonify({'error': f'Customer {customer_id} not found'}), 404

        customer_data = customer_row.iloc[0].to_dict()

        # Convert numeric types
        customer_data['ChurnProbability'] = float(customer_data['ChurnProbability'])
        customer_data['RF_Probability'] = float(customer_data['RF_Probability'])
        customer_data['GB_Probability'] = float(customer_data['GB_Probability'])
        customer_data['PredictedChurn'] = int(customer_data['PredictedChurn'])
        customer_data['ActualChurn'] = int(customer_data['ActualChurn'])
        # FIX: Convert Categorical RiskLevel to plain string
        customer_data['RiskLevel'] = str(customer_data.get('RiskLevel', ''))

        # FIX: Safe NaN handling — guard against non-scalar values
        for key, value in list(customer_data.items()):
            if value is None:
                customer_data[key] = None
            elif np.isscalar(value) and pd.isna(value):
                customer_data[key] = None
            elif hasattr(value, 'item'):
                customer_data[key] = value.item()

        # FIX: Use positional index to correctly index into shap_values_global
        customer_pos = df_predictions.index.get_loc(customer_row.index[0])
        customer_shap = shap_values_global[customer_pos]  # shape: (n_features,)

        shap_factors = []
        for i, feature_name in enumerate(X_feature_names):
            feature_value = customer_data.get(feature_name)

            # FIX: Safely extract scalar regardless of array shape
            shap_val = customer_shap[i]
            if hasattr(shap_val, '__len__'):
                shap_val = float(np.array(shap_val).flat[0])
            else:
                shap_val = float(shap_val)

            # FIX: Use safe_feature_value to handle strings like 'Mobile Phone'
            shap_factors.append({
                'feature': feature_name,
                'value': safe_feature_value(feature_value),
                'shap_value': shap_val,
                'impact': 'increases' if shap_val > 0 else 'decreases'
            })

        shap_factors.sort(key=lambda x: abs(x['shap_value']), reverse=True)

        strategies = get_retention_strategies(customer_data)

        return jsonify({
            'customer': customer_data,
            'strategies': strategies,
            'shap_explanation': shap_factors[:8]  # Top 8 SHAP factors
        })

    except Exception as e:
        print(f"[API] ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400


@app.route('/shap-summary', methods=['GET'])
def get_shap_summary():
    """Get overall SHAP feature importance"""
    try:
        mean_shap = np.abs(shap_values_global).mean(axis=0)

        summary = []
        for i, feature_name in enumerate(X_feature_names):
            summary.append({
                'feature': feature_name,
                'importance': float(mean_shap[i])
            })

        summary.sort(key=lambda x: x['importance'], reverse=True)

        return jsonify({'feature_importance': summary})

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/statistics', methods=['GET'])
def get_statistics():
    """Get overall statistics"""
    try:
        stats = {
            'total_customers': len(df_predictions),
            'predicted_churn': int((df_predictions['PredictedChurn'] == 1).sum()),
            'actual_churn': int((df_predictions['ActualChurn'] == 1).sum()),
            'high_risk': int((df_predictions['RiskLevel'] == 'High').sum()),
            'medium_risk': int((df_predictions['RiskLevel'] == 'Medium').sum()),
            'low_risk': int((df_predictions['RiskLevel'] == 'Low').sum()),
            'avg_churn_probability': float(df_predictions['ChurnProbability'].mean()),
            'churn_rate': float((df_predictions['ActualChurn'] == 1).mean() * 100),
            'model_type': 'RF + XGBoost + SHAP' if XGBOOST_AVAILABLE else 'RF + GB + SHAP'
        }

        return jsonify(stats)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


def get_retention_strategies(data):
    """Generate personalized retention strategies based on customer attributes"""
    strategies = []
    churn_prob = data.get('ChurnProbability', 0)

    # 1. CRITICAL - Very High Churn Risk
    if churn_prob > 0.7:
        strategies.append({
            'title': '🚨 CRITICAL: Immediate VIP Intervention',
            'description': f'Customer has {(churn_prob*100):.1f}% churn risk. Assign dedicated account manager, offer 30% discount, and priority support',
            'priority': 'Critical'
        })

    # 2. INACTIVITY - Days Since Last Order
    days_since = data.get('DaySinceLastOrder', 0)
    if days_since and days_since > 60:
        strategies.append({
            'title': f'⏰ Re-Engagement Campaign (Inactive {days_since} days)',
            'description': f'Customer hasn\'t ordered in {days_since} days. Send "We miss you" email with 20% comeback discount and free shipping',
            'priority': 'Critical' if days_since > 90 else 'High'
        })

    # 3. COMPLAINTS - Customer Dissatisfaction
    if data.get('Complain', 0) == 1:
        strategies.append({
            'title': '😞 Complaint Resolution & Apology',
            'description': 'Customer has filed complaint. Personal call from manager, issue resolution, apology gift card worth $50',
            'priority': 'Critical'
        })

    # 4. DISTANCE - Warehouse to Home
    distance = data.get('WarehouseToHome', 0)
    if distance and distance > 15:
        strategies.append({
            'title': f'🚚 Distance Compensation ({distance}km away)',
            'description': f'Customer lives {distance}km from warehouse. Offer free delivery for all orders or partner with local pickup points',
            'priority': 'High'
        })

    # 5. TENURE - New Customers
    tenure = data.get('Tenure', 0)
    if tenure and tenure < 3:
        strategies.append({
            'title': f'👋 New Customer Onboarding ({tenure} months)',
            'description': 'New customer at risk. Send welcome kit, personalized onboarding guide, and first 3 months loyalty bonus',
            'priority': 'High'
        })

    # 6. SATISFACTION SCORE - Low Satisfaction
    satisfaction = data.get('SatisfactionScore', 5)
    if satisfaction and satisfaction < 3:
        strategies.append({
            'title': f'⭐ Low Satisfaction Alert (Score: {satisfaction}/5)',
            'description': f'Customer rated satisfaction as {satisfaction}/5. Immediate feedback call, service improvement plan, and compensation offer',
            'priority': 'Critical'
        })

    # 7. ORDER COUNT - Low Purchase Frequency
    order_count = data.get('OrderCount', 0)
    if order_count and order_count < 3:
        strategies.append({
            'title': f'📦 Low Engagement ({order_count} orders)',
            'description': f'Only {order_count} orders placed. Send personalized product recommendations, "buy 2 get 1 free" offer',
            'priority': 'Medium'
        })

    # 8. CASHBACK - Low Cashback Usage
    cashback = data.get('CashbackAmount', 0)
    if cashback != None and cashback < 100:
        strategies.append({
            'title': f'💰 Cashback Boost (Current: ${cashback})',
            'description': f'Low cashback utilization. Offer triple cashback on next 3 orders, send cashback education guide',
            'priority': 'Medium'
        })

    # 9. COUPON USAGE - Not Using Coupons
    coupons = data.get('CouponUsed', 0)
    if coupons != None and coupons < 2:
        strategies.append({
            'title': f'🎟️ Coupon Education ({coupons} used)',
            'description': 'Customer rarely uses coupons. Send exclusive coupon pack worth 25% off, simplify coupon redemption process',
            'priority': 'Low'
        })

    # 10. APP USAGE - Low Digital Engagement
    app_hours = data.get('HourSpendOnApp', 0)
    if app_hours != None and app_hours < 1:
        strategies.append({
            'title': f'📱 App Engagement ({app_hours}h spent)',
            'description': 'Low app usage. Send app-exclusive deals, gamify shopping experience, offer app tutorial',
            'priority': 'Medium'
        })

    # 11. PREFERRED CATEGORY - Category-Specific Offers
    category = data.get('PreferedOrderCat', '')
    if category:
        category_strategies = {
            'Fashion': 'Send style guide, early access to new collections, personal stylist service',
            'Mobile Phone': 'Offer extended warranty, trade-in program, tech support hotline',
            'Laptop & Accessory': 'Free setup service, extended return policy, bundled accessories discount',
            'Grocery': 'Subscribe & save on essentials, recipe suggestions, bulk purchase discounts'
        }
        if category in category_strategies:
            strategies.append({
                'title': f'🛍️ {category} Category Specialist',
                'description': category_strategies[category],
                'priority': 'Medium'
            })

    # 12. PAYMENT MODE - Encourage Better Payment Methods
    payment = data.get('PreferredPaymentMode', '')
    if payment == 'COD' or payment == 'Cash on Delivery':
        strategies.append({
            'title': '💳 Payment Method Upgrade',
            'description': 'Using COD. Offer 5% instant discount on UPI/card payments, simplify payment setup',
            'priority': 'Low'
        })

    # 13. MARITAL STATUS - Life Event Targeting
    marital = data.get('MaritalStatus', '')
    if marital == 'Single':
        strategies.append({
            'title': '👤 Single Customer Perks',
            'description': 'Single-portion sizes, student discounts, roommate referral program',
            'priority': 'Low'
        })

    # 14. GENDER-BASED PERSONALIZATION
    gender = data.get('Gender', '')
    if gender:
        strategies.append({
            'title': f'🎯 {gender}-Focused Campaigns',
            'description': f'Curated collections for {gender}, targeted newsletter content, personalized shopping experience',
            'priority': 'Low'
        })

    # 15. DEVICE REGISTERED - Multi-Device Experience
    devices = data.get('NumberOfDeviceRegistered', 0)
    if devices and devices == 1:
        strategies.append({
            'title': '📲 Multi-Device Access',
            'description': 'Only 1 device registered. Encourage app installation on multiple devices, sync preferences across platforms',
            'priority': 'Low'
        })

    # 16. AGE-BASED TARGETING
    age = data.get('Age', 0)
    if age:
        if age < 25:
            strategies.append({
                'title': f'🎓 Youth Program (Age: {age})',
                'description': 'Student discounts, trendy product alerts, social media contests, influencer partnerships',
                'priority': 'Medium'
            })
        elif age > 55:
            strategies.append({
                'title': f'👴 Senior Citizen Benefits (Age: {age})',
                'description': 'Easy navigation, phone support priority, health products focus, senior discounts',
                'priority': 'Medium'
            })

    # 17. ORDER AMOUNT HIKE - Reward Growth
    hike = data.get('OrderAmountHikeFromlastYear', 0)
    if hike and hike < 10:
        strategies.append({
            'title': f'📈 Spending Stagnation ({hike}% growth)',
            'description': 'Low spending growth. Offer upsell bundles, loyalty tier upgrade, spend-based rewards',
            'priority': 'Medium'
        })

    # If no specific strategies triggered, add general ones
    if len(strategies) == 0:
        strategies.append({
            'title': '🌟 General Retention Program',
            'description': 'Enroll in loyalty program, send personalized recommendations, quarterly check-in',
            'priority': 'Low'
        })

    # Sort by priority
    priority_order = {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}
    strategies.sort(key=lambda x: priority_order.get(x['priority'], 4))

    return strategies[:8]  # Return top 8 most relevant strategies


if __name__ == '__main__':
    train_model()
    app.run(debug=True, port=5001)