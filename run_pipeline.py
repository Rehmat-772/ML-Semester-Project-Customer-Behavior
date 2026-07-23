import os
import warnings
warnings.filterwarnings('ignore')
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
from sklearn.cluster import KMeans

from data.download_data import download_data
from src.preprocessing import clean_data, assign_category_map, calculate_customer_features, split_customers, load_category_map
from src.models import QNetwork
from src.rl_env import CustomerEnv, TabularQLearner, ReplayBuffer

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def main():
    print("=================== STARTING ML PIPELINE ===================")
    
    # 1. DOWNLOAD DATA
    print("\n--- Step 1: Downloading Online Retail dataset ---")
    download_data()
    
    # 2. DATA PREPROCESSING
    print("\n--- Step 2: Running Data Preprocessing ---")
    csv_path = 'data/online_retail.csv'
    if os.path.exists(csv_path):
        print(f"Loading CSV dataset from {csv_path}...")
        raw_df = pd.read_csv(csv_path)
    else:
        print("Loading Excel dataset...")
        raw_df = pd.read_excel('data/Online Retail.xlsx')
    print(f"Raw data shape: {raw_df.shape}")
    
    df_cleaned = clean_data(raw_df)
    print(f"Cleaned data shape: {df_cleaned.shape}")
    
    category_map = load_category_map('category_map.json')
    df_mapped = assign_category_map(df_cleaned, category_map)
    print(f"Mapped data shape: {df_mapped.shape}")
    
    cust_df = calculate_customer_features(df_mapped, category_map)
    print(f"Customer feature shape: {cust_df.shape}")
    
    train_df, val_df, test_df = split_customers(cust_df)
    print(f"Splits - Train: {train_df.shape[0]}, Val: {val_df.shape[0]}, Test: {test_df.shape[0]}")
    
    # Save CSVs
    df_mapped.to_csv('data/cleaned_transactions.csv', index=False)
    cust_df.to_csv('data/customer_features.csv', index=False)
    train_df.to_csv('data/train_features.csv', index=False)
    val_df.to_csv('data/val_features.csv', index=False)
    test_df.to_csv('data/test_features.csv', index=False)
    print("Saved preprocessing datasets.")
    
    # 3. PCA & LDA (PHASE 1)
    print("\n--- Step 3: Running PCA and LDA ---")
    threshold = train_df['Monetary'].quantile(0.80)
    print(f"High-Value Monetary threshold: ${threshold:.2f}")
    
    train_df['HighValue'] = (train_df['Monetary'] >= threshold).astype(int)
    val_df['HighValue'] = (val_df['Monetary'] >= threshold).astype(int)
    test_df['HighValue'] = (test_df['Monetary'] >= threshold).astype(int)
    
    cat_cols = ['Homeware_SpendPct', 'Stationery_SpendPct', 'Gadgets_SpendPct', 'Decorations_SpendPct', 'Kitchenware_SpendPct']
    
    scaler_cat = StandardScaler()
    X_train_cat = scaler_cat.fit_transform(train_df[cat_cols])
    X_val_cat = scaler_cat.transform(val_df[cat_cols])
    X_test_cat = scaler_cat.transform(test_df[cat_cols])
    
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_cat)
    X_test_pca = pca.transform(X_test_cat)
    
    joblib.dump(scaler_cat, 'models/scaler_cat.pkl')
    joblib.dump(pca, 'models/pca.pkl')
    
    lda = LinearDiscriminantAnalysis()
    X_train_lda = lda.fit_transform(X_train_cat, train_df['HighValue'])
    X_test_lda = lda.transform(X_test_cat)
    joblib.dump(lda, 'models/lda.pkl')
    
    # Save PCA scatter plots
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    colors = {0: 'blue', 1: 'green'}
    labels = {0: 'Low Value', 1: 'High Value'}
    for val in [0, 1]:
        mask = train_df['HighValue'] == val
        ax[0].scatter(X_train_pca[mask, 0], X_train_pca[mask, 1], alpha=0.5, c=colors[val], label=labels[val], s=15)
    ax[0].set_title('PC1 vs PC2 Projection')
    ax[0].set_xlabel('PC1')
    ax[0].set_ylabel('PC2')
    ax[0].legend()
    
    # LDA plot
    for val in [0, 1]:
        mask = train_df['HighValue'] == val
        ax[1].hist(X_train_lda[mask, 0], bins=20, alpha=0.5, color=colors[val], label=labels[val])
    ax[1].set_title('LDA 1D Projection Histogram')
    ax[1].set_xlabel('LDA Component')
    ax[1].legend()
    plt.tight_layout()
    plt.savefig('notebooks/pca_plots.png')
    plt.close()
    print("PCA/LDA models saved and plots created.")
    
    # 4. CLASSIFICATION (PHASE 2)
    print("\n--- Step 4: Training Classification Models ---")
    train_states = pd.DataFrame({
        'Recency': train_df['Recency'],
        'Frequency': train_df['Frequency'],
        'Monetary': train_df['Monetary'],
        'PC1': X_train_pca[:, 0],
        'PC2': X_train_pca[:, 1]
    })
    val_states = pd.DataFrame({
        'Recency': val_df['Recency'],
        'Frequency': val_df['Frequency'],
        'Monetary': val_df['Monetary'],
        'PC1': pca.transform(X_val_cat)[:, 0],
        'PC2': pca.transform(X_val_cat)[:, 1]
    })
    test_states = pd.DataFrame({
        'Recency': test_df['Recency'],
        'Frequency': test_df['Frequency'],
        'Monetary': test_df['Monetary'],
        'PC1': X_test_pca[:, 0],
        'PC2': X_test_pca[:, 1]
    })
    
    scaler_state = StandardScaler()
    X_train_scaled = scaler_state.fit_transform(train_states)
    X_val_scaled = scaler_state.transform(val_states)
    X_test_scaled = scaler_state.transform(test_states)
    joblib.dump(scaler_state, 'models/scaler_state.pkl')
    
    # Hyperparameter tuning using CV
    print("Tuning classifiers...")
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), activation='relu', solver='adam', max_iter=500, random_state=42)
    mlp_params = {'alpha': [0.0001, 0.01], 'learning_rate_init': [0.001, 0.01]}
    grid_mlp = GridSearchCV(mlp, mlp_params, cv=5, scoring='f1', n_jobs=-1)
    grid_mlp.fit(X_train_scaled, train_df['HighValue'])
    best_mlp = grid_mlp.best_estimator_
    
    rf = RandomForestClassifier(random_state=42)
    rf_params = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
    grid_rf = GridSearchCV(rf, rf_params, cv=5, scoring='f1', n_jobs=-1)
    grid_rf.fit(X_train_scaled, train_df['HighValue'])
    best_rf = grid_rf.best_estimator_
    
    # Val evaluation to select model
    mlp_val_f1 = f1_score(val_df['HighValue'], best_mlp.predict(X_val_scaled))
    rf_val_f1 = f1_score(val_df['HighValue'], best_rf.predict(X_val_scaled))
    final_clf = best_rf if rf_val_f1 > mlp_val_f1 else best_mlp
    
    joblib.dump(best_mlp, 'models/mlp_classifier.pkl')
    joblib.dump(best_rf, 'models/rf_classifier.pkl')
    joblib.dump(final_clf, 'models/final_classifier.pkl')
    print(f"Final Classifier chosen: {final_clf.__class__.__name__} (Val F1: {max(mlp_val_f1, rf_val_f1):.4f})")
    
    # Save Confusion Matrices
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(test_df['HighValue'], best_mlp.predict(X_test_scaled), ax=ax[0], cmap='Blues')
    ax[0].set_title('MLP Confusion Matrix')
    ConfusionMatrixDisplay.from_predictions(test_df['HighValue'], best_rf.predict(X_test_scaled), ax=ax[1], cmap='Greens')
    ax[1].set_title('Random Forest Confusion Matrix')
    plt.tight_layout()
    plt.savefig('notebooks/classification_cm.png')
    plt.close()
    
    # 5. REGRESSION (PHASE 2)
    print("\n--- Step 5: Training Regression Models ---")
    df_feat = df_mapped[df_mapped['InvoiceDate'] < '2011-09-01'].copy()
    df_targ = df_mapped[df_mapped['InvoiceDate'] >= '2011-09-01'].copy()
    
    feat_cust = calculate_customer_features(df_feat, category_map)
    targ_cust = df_targ.groupby('CustomerID')['TotalPrice'].sum().reset_index().rename(columns={'TotalPrice': 'NextPeriodSpend'})
    reg_df = feat_cust.merge(targ_cust, on='CustomerID', how='left').fillna({'NextPeriodSpend': 0.0})
    
    train_reg, val_reg, test_reg = split_customers(reg_df)
    
    scaler_reg_cat = StandardScaler()
    X_train_reg_cat = scaler_reg_cat.fit_transform(train_reg[cat_cols])
    X_test_reg_cat = scaler_reg_cat.transform(test_reg[cat_cols])
    
    pca_reg = PCA(n_components=2)
    X_train_reg_pc = pca_reg.fit_transform(X_train_reg_cat)
    X_test_reg_pc = pca_reg.transform(X_test_reg_cat)
    
    joblib.dump(scaler_reg_cat, 'models/scaler_reg_cat.pkl')
    joblib.dump(pca_reg, 'models/pca_reg.pkl')
    
    train_reg_states = pd.DataFrame({
        'Recency': train_reg['Recency'],
        'Frequency': train_reg['Frequency'],
        'Monetary': train_reg['Monetary'],
        'PC1': X_train_reg_pc[:, 0],
        'PC2': X_train_reg_pc[:, 1]
    })
    test_reg_states = pd.DataFrame({
        'Recency': test_reg['Recency'],
        'Frequency': test_reg['Frequency'],
        'Monetary': test_reg['Monetary'],
        'PC1': X_test_reg_pc[:, 0],
        'PC2': X_test_reg_pc[:, 1]
    })
    
    scaler_reg_state = StandardScaler()
    X_train_reg_scaled = scaler_reg_state.fit_transform(train_reg_states)
    X_test_reg_scaled = scaler_reg_state.transform(test_reg_states)
    joblib.dump(scaler_reg_state, 'models/scaler_reg_state.pkl')
    
    mlp_reg = MLPRegressor(hidden_layer_sizes=(32, 16), activation='relu', solver='adam', max_iter=1000, random_state=42, early_stopping=True)
    mlp_reg.fit(X_train_reg_scaled, train_reg['NextPeriodSpend'])
    joblib.dump(mlp_reg, 'models/revenue_regressor.pkl')
    
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_reg_scaled, train_reg['NextPeriodSpend'])
    
    mlp_reg_pred = mlp_reg.predict(X_test_reg_scaled)
    lin_reg_pred = lin_reg.predict(X_test_reg_scaled)
    
    print(f"MLP Regressor Test RMSE: {np.sqrt(mean_squared_error(test_reg['NextPeriodSpend'], mlp_reg_pred)):.4f}")
    print(f"Linear Regression Test RMSE: {np.sqrt(mean_squared_error(test_reg['NextPeriodSpend'], lin_reg_pred)):.4f}")
    
    plt.figure(figsize=(6, 5))
    plt.scatter(test_reg['NextPeriodSpend'], mlp_reg_pred, alpha=0.5, c='darkblue')
    plt.plot([0, max(test_reg['NextPeriodSpend'])], [0, max(test_reg['NextPeriodSpend'])], color='red', linestyle='--')
    plt.title('Predicted vs Actual Next Quarter Spend')
    plt.xlabel('Actual Spend')
    plt.ylabel('Predicted Spend')
    plt.savefig('notebooks/predicted_vs_actual.png')
    plt.close()
    print("Regression models trained and plots created.")
    
    # 6. REINFORCEMENT LEARNING (PHASE 3)
    print("\n--- Step 6: Training RL Agents ---")
    train_states_all = get_states_df(train_df, scaler_cat, pca)
    test_states_all = get_states_df(test_df, scaler_cat, pca)
    
    kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
    kmeans.fit(train_states_all)
    joblib.dump(kmeans, 'models/kmeans.pkl')
    
    env = CustomerEnv(train_df, mlp_reg, scaler_state)
    learner = TabularQLearner(n_states=8, n_actions=3, lr=0.1, gamma=0.9)
    
    # Pre-convert to NumPy and pre-discretize to eliminate pandas iloc and scikit-learn call overhead
    train_states_arr = train_states_all.values
    train_states_discrete = kmeans.predict(train_states_all)
    
    episodes = 500
    tabular_rewards = []
    for ep in range(episodes):
        total_reward = 0
        indices = list(range(len(train_states_all)))
        random.shuffle(indices)
        for idx in indices:
            s_unscaled = train_states_arr[idx]
            s_discrete = train_states_discrete[idx]
            a = learner.select_action(s_discrete)
            next_s_unscaled, r, purchase = env.step(s_unscaled, a)
            next_s_discrete = kmeans.predict(next_s_unscaled.reshape(1, -1))[0]
            learner.update(s_discrete, a, r, next_s_discrete)
            total_reward += r
        learner.decay_epsilon()
        tabular_rewards.append(total_reward / len(train_states_all))
    
    np.save('models/q_table.npy', learner.q_table)
    print("Tabular Q-learning trained successfully.")
    
    # DQN Training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_net = QNetwork(state_dim=5, action_dim=3).to(device)
    target_net = QNetwork(state_dim=5, action_dim=3).to(device)
    target_net.load_state_dict(q_net.state_dict())
    
    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    buffer = ReplayBuffer(capacity=2000)
    
    episodes_dqn = 300
    dqn_rewards = []
    epsilon_dqn = 1.0
    epsilon_decay_dqn = 0.995
    epsilon_min_dqn = 0.05
    batch_size = 64
    
    train_states_arr = train_states_all.values
    train_states_scaled = scaler_state.transform(train_states_all)
    
    for ep in range(episodes_dqn):
        total_reward = 0
        indices = list(range(len(train_states_all)))
        random.shuffle(indices)
        for idx in indices:
            s_unscaled = train_states_arr[idx]
            s_scaled = train_states_scaled[idx]
            
            if random.random() < epsilon_dqn:
                a = random.randint(0, 2)
            else:
                with torch.no_grad():
                    state_t = torch.FloatTensor(s_scaled).to(device)
                    a = torch.argmax(q_net(state_t)).item()
                    
            next_s_unscaled, r, purchase = env.step(s_unscaled, a)
            next_s_scaled = scaler_state.transform(next_s_unscaled.reshape(1, -1))[0]
            
            buffer.push(s_scaled, a, r, next_s_scaled, False)
            total_reward += r
            
            if len(buffer) > batch_size and idx % 10 == 0:
                states_b, actions_b, rewards_b, next_states_b, dones_b = buffer.sample(batch_size)
                states_t = torch.FloatTensor(states_b).to(device)
                actions_t = torch.LongTensor(actions_b).to(device)
                rewards_t = torch.FloatTensor(rewards_b).to(device)
                next_states_t = torch.FloatTensor(next_states_b).to(device)
                
                q_values = q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    max_next_q_values = target_net(next_states_t).max(1)[0]
                    target_q_values = rewards_t + 0.9 * max_next_q_values
                loss = nn.MSELoss()(q_values, target_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        epsilon_dqn = max(epsilon_min_dqn, epsilon_dqn * epsilon_decay_dqn)
        dqn_rewards.append(total_reward / len(train_states_all))
        if (ep + 1) % 20 == 0:
            target_net.load_state_dict(q_net.state_dict())
            
    torch.save(q_net.state_dict(), 'models/dqn_model.pt')
    print("DQN trained successfully.")
    
    # Save training curve plots
    plt.figure(figsize=(10, 5))
    plt.plot(tabular_rewards, label='Tabular Q-Learning', color='darkorange', alpha=0.8)
    plt.plot(dqn_rewards, label='Deep Q-Network (DQN)', color='royalblue', alpha=0.8)
    plt.title('RL Training Progress (Average Reward per Customer)')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward ($)')
    plt.legend()
    plt.grid(True)
    plt.savefig('notebooks/rl_learning_curves.png')
    plt.close()
    
    # Evaluation
    test_env = CustomerEnv(test_df, mlp_reg, scaler_state)
    dqn_profit = 0.0
    tabular_profit = 0.0
    no_action_profit = 0.0
    random_profit = 0.0
    
    q_table = learner.q_table
    q_net.eval()
    
    for idx in range(len(test_states_all)):
        s_unscaled = test_states_all.iloc[idx].values
        s_scaled = scaler_state.transform(s_unscaled.reshape(1, -1))[0]
        s_discrete = kmeans.predict(s_unscaled.reshape(1, -1))[0]
        
        # DQN
        with torch.no_grad():
            state_t = torch.FloatTensor(s_scaled).to(device)
            a_dqn = torch.argmax(q_net(state_t)).item()
        _, r_dqn, _ = test_env.step(s_unscaled, a_dqn)
        dqn_profit += r_dqn
        
        # Tabular
        a_tab = np.argmax(q_table[s_discrete])
        _, r_tab, _ = test_env.step(s_unscaled, a_tab)
        tabular_profit += r_tab
        
        # No Action
        _, r_no_action, _ = test_env.step(s_unscaled, 0)
        no_action_profit += r_no_action
        
        # Random
        a_rand = random.randint(0, 2)
        _, r_rand, _ = test_env.step(s_unscaled, a_rand)
        random_profit += r_rand
        
    print(f"Evaluation profit on test customers:\n"
          f"DQN: ${dqn_profit:,.2f}\n"
          f"Tabular Q: ${tabular_profit:,.2f}\n"
          f"No Action: ${no_action_profit:,.2f}\n"
          f"Random: ${random_profit:,.2f}")
          
    plt.figure(figsize=(8, 4))
    plt.bar(['DQN Policy', 'Tabular Q-learning', 'Always No-Action', 'Random Action'], 
            [dqn_profit, tabular_profit, no_action_profit, random_profit],
            color=['darkblue', 'orange', 'grey', 'red'])
    plt.title('Total Net Profit Comparison on Test Customers')
    plt.ylabel('Net Profit ($)')
    plt.grid(axis='y', linestyle=':')
    plt.savefig('notebooks/policy_comparison.png')
    plt.close()
    print("=================== PIPELINE EXECUTION COMPLETED ===================")

def get_states_df(df, scaler_c, pca_m):
    cat_cols = ['Homeware_SpendPct', 'Stationery_SpendPct', 'Gadgets_SpendPct', 'Decorations_SpendPct', 'Kitchenware_SpendPct']
    X_cat = scaler_c.transform(df[cat_cols])
    pc = pca_m.transform(X_cat)
    return pd.DataFrame({
        'Recency': df['Recency'],
        'Frequency': df['Frequency'],
        'Monetary': df['Monetary'],
        'PC1': pc[:, 0],
        'PC2': pc[:, 1]
    })

if __name__ == '__main__':
    main()
