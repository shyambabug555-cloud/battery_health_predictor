# battery_health_predictor_fixed.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# XGBoost
import xgboost as xgb

# Neural Networks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, Conv1D, MaxPooling1D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("All libraries imported successfully!")

class NASA_Battery_Predictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.results = {}
        self.sequence_length = 10
        self.eol_threshold = 80.0
        self.dataset_path = r"C:\Users\gupta\OneDrive\Desktop\nz\battery_dataset"
        
    def load_custom_data(self):
        """Load data from your custom battery_dataset folder"""
        print(f"Loading data from: {self.dataset_path}")
        
        if not os.path.exists(self.dataset_path):
            print(f"Dataset path not found: {self.dataset_path}")
            return self.create_sample_data()
        
        csv_files = glob.glob(os.path.join(self.dataset_path, "*.csv"))
        
        # Exclude metadata.csv as it's not battery cycling data
        csv_files = [f for f in csv_files if 'metadata' not in os.path.basename(f).lower()]
        
        if not csv_files:
            print("No CSV files found in the dataset folder!")
            return self.create_sample_data()
        
        print(f"Found {len(csv_files)} CSV files:")
        for file in csv_files:
            print(f"  - {os.path.basename(file)}")
        
        all_data = []
        
        for file_path in csv_files:
            try:
                battery_name = os.path.basename(file_path).split('.')[0]
                print(f"\nReading {battery_name}...")
                
                df = pd.read_csv(file_path)
                print(f"  Columns: {df.columns.tolist()}")
                print(f"  Shape: {df.shape}")
                
                # Process only battery cycling data files
                processed_df = self.process_battery_cycling_data(df, battery_name)
                
                if processed_df is not None and len(processed_df) > 0:
                    all_data.append(processed_df)
                    print(f"  ✓ Processed {len(processed_df)} cycles")
                else:
                    print(f"  ✗ Could not process {battery_name}")
                    
            except Exception as e:
                print(f"  ✗ Error processing {file_path}: {e}")
        
        if not all_data:
            raise ValueError("No data could be processed from the dataset folder!")
        
        combined_data = pd.concat(all_data, ignore_index=True)
        
        print(f"\n📊 Dataset Summary:")
        print(f"Total batteries: {len(combined_data['Battery'].unique())}")
        print(f"Total cycles: {len(combined_data)}")
        
        return combined_data
    
    def process_battery_cycling_data(self, df, battery_name):
        """Process battery cycling data with proper SOH calculation"""
        try:
            # Check if this is cycling data (should have Cycle_Index and Capacity_Ah)
            if 'Cycle_Index' not in df.columns or 'Capacity_Ah' not in df.columns:
                print(f"  Skipping {battery_name} - not cycling data")
                return None
            
            # Group by cycle to get cycle-level data
            cycle_data = []
            
            for cycle_num in df['Cycle_Index'].unique():
                cycle_df = df[df['Cycle_Index'] == cycle_num]
                
                if len(cycle_df) < 3:  # Skip cycles with too few measurements
                    continue
                
                # Get discharge capacity (negative current)
                discharge_data = cycle_df[cycle_df['Current_A'] < 0]
                if len(discharge_data) == 0:
                    # If no discharge data, use the last capacity measurement
                    discharge_capacity = abs(cycle_df['Capacity_Ah'].iloc[-1])
                else:
                    discharge_capacity = abs(discharge_data['Capacity_Ah'].iloc[-1])
                
                # Skip if capacity is zero or very small
                if discharge_capacity < 0.1:
                    continue
                
                # Calculate features for this cycle
                features = {
                    'Battery': battery_name,
                    'Cycle_Index': cycle_num,
                    'Capacity_Ah': discharge_capacity,
                    'Voltage_Mean': cycle_df['Voltage_V'].mean(),
                    'Voltage_Std': cycle_df['Voltage_V'].std(),
                    'Current_Mean': cycle_df['Current_A'].mean(),
                    'Current_Std': cycle_df['Current_A'].std(),
                    'Temperature_Mean': cycle_df['Temperature_C'].mean(),
                    'Temperature_Std': cycle_df['Temperature_C'].std(),
                }
                
                cycle_data.append(features)
            
            if not cycle_data:
                return None
                
            result_df = pd.DataFrame(cycle_data)
            
            # Calculate SOH based on maximum capacity in first few cycles
            first_cycles = result_df[result_df['Cycle_Index'] <= 10]
            if len(first_cycles) > 0:
                initial_capacity = first_cycles['Capacity_Ah'].max()
            else:
                initial_capacity = result_df['Capacity_Ah'].max()
            
            result_df['SOH'] = (result_df['Capacity_Ah'] / initial_capacity) * 100
            
            # Add internal resistance approximation
            result_df['Internal_Resistance'] = 0.1 + (result_df['Cycle_Index'] - 1) * 0.0001
            
            return result_df
            
        except Exception as e:
            print(f"Error processing {battery_name}: {e}")
            return None
    
    def create_features(self, df):
        """Create advanced features with data cleaning"""
        print("Creating advanced features...")
        
        features_df = df.copy()
        
        # Data cleaning - remove infinite and very large values
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # Replace inf with nan
            features_df[col] = features_df[col].replace([np.inf, -np.inf], np.nan)
            # Remove very large values (beyond 6 standard deviations)
            if features_df[col].notna().sum() > 0:
                mean_val = features_df[col].mean()
                std_val = features_df[col].std()
                if std_val > 0:
                    features_df[col] = features_df[col].clip(
                        lower=mean_val - 6*std_val,
                        upper=mean_val + 6*std_val
                    )
        
        battery_data = []
        
        for battery in features_df['Battery'].unique():
            batt_df = features_df[features_df['Battery'] == battery].copy().sort_values('Cycle_Index')
            
            # Basic rolling features
            for window in [3, 5]:
                batt_df[f'Capacity_Roll_Mean_{window}'] = batt_df['Capacity_Ah'].rolling(window=window, min_periods=1).mean()
                batt_df[f'SOH_Roll_Mean_{window}'] = batt_df['SOH'].rolling(window=window, min_periods=1).mean()
                batt_df[f'Voltage_Roll_Std_{window}'] = batt_df['Voltage_Mean'].rolling(window=window, min_periods=1).std()
            
            # Rate of change features
            batt_df['Capacity_Change_Rate'] = batt_df['Capacity_Ah'].diff()
            batt_df['SOH_Change_Rate'] = batt_df['SOH'].diff()
            
            # Cumulative features
            batt_df['Cumulative_Cycles'] = range(1, len(batt_df) + 1)
            
            battery_data.append(batt_df)
        
        combined_data = pd.concat(battery_data, ignore_index=True)
        
        # Fill NaN values safely
        combined_data = combined_data.fillna(method='bfill').fillna(method='ffill')
        
        # Final cleanup - replace any remaining NaN with 0
        combined_data = combined_data.fillna(0)
        
        # Remove any infinite values that might remain
        for col in combined_data.select_dtypes(include=[np.number]).columns:
            combined_data[col] = combined_data[col].replace([np.inf, -np.inf], 0)
        
        # Define feature columns
        non_feature_cols = ['Battery', 'Cycle_Index', 'SOH']
        self.feature_names = [col for col in combined_data.columns if col not in non_feature_cols]
        
        print(f"Created {len(self.feature_names)} features after data cleaning")
        print(f"Final data shape: {combined_data.shape}")
        
        return combined_data
    
    def prepare_sequences(self, data, seq_length=10):
        """Prepare sequences for LSTM training with data validation"""
        sequences_X, sequences_y = [], []
        
        for battery in data['Battery'].unique():
            batt_data = data[data['Battery'] == battery].sort_values('Cycle_Index')
            
            if len(batt_data) <= seq_length:
                continue
                
            for i in range(len(batt_data) - seq_length):
                seq_features = batt_data.iloc[i:i+seq_length][self.feature_names].values
                
                # Check for invalid values in the sequence
                if np.any(np.isnan(seq_features)) or np.any(np.isinf(seq_features)):
                    continue
                    
                target_soh = batt_data.iloc[i+seq_length]['SOH']
                
                sequences_X.append(seq_features)
                sequences_y.append(target_soh)
        
        print(f"Created {len(sequences_X)} valid sequences")
        return np.array(sequences_X), np.array(sequences_y)
    
    def build_lstm_model(self, input_shape):
        """Build LSTM Neural Network"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(32, return_sequences=True),
            Dropout(0.2),
            
            LSTM(16),
            Dropout(0.1),
            
            Dense(32, activation='relu'),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(optimizer=Adam(0.001), loss='mse', metrics=['mae'])
        return model
    
    def build_gru_model(self, input_shape):
        """Build GRU Neural Network"""
        model = Sequential([
            GRU(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            BatchNormalization(),
            
            GRU(32),
            Dropout(0.1),
            
            Dense(32, activation='relu'),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(optimizer=Adam(0.001), loss='mse', metrics=['mae'])
        return model
    
    def build_cnn_model(self, input_shape):
        """Build 1D CNN Model"""
        model = Sequential([
            Conv1D(64, 3, activation='relu', input_shape=input_shape),
            MaxPooling1D(2),
            Dropout(0.2),
            
            Conv1D(32, 3, activation='relu'),
            MaxPooling1D(2),
            Dropout(0.2),
            
            Flatten(),
            Dense(32, activation='relu'),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(optimizer=Adam(0.001), loss='mse', metrics=['mae'])
        return model
    
    def train_models(self, train_data):
        """Train all models with robust data handling"""
        print("Training models...")
        
        # Prepare sequential data
        X_seq, y_seq = self.prepare_sequences(train_data, self.sequence_length)
        
        if len(X_seq) == 0:
            print("Not enough data for sequence models. Using simple approach.")
            return self.train_simple_models(train_data)
        
        print(f"Sequence data shape: {X_seq.shape}")
        
        # Use RobustScaler which is less sensitive to outliers
        self.scalers['sequence'] = RobustScaler()
        
        # Flatten, scale, and reshape
        X_flat = X_seq.reshape(-1, X_seq.shape[2])
        X_flat_scaled = self.scalers['sequence'].fit_transform(X_flat)
        X_seq_scaled = X_flat_scaled.reshape(X_seq.shape)
        
        # Final check for invalid values
        if np.any(np.isnan(X_seq_scaled)) or np.any(np.isinf(X_seq_scaled)):
            print("Warning: Scaled data contains invalid values. Replacing with 0.")
            X_seq_scaled = np.nan_to_num(X_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_seq_scaled, y_seq, test_size=0.2, random_state=42
        )
        
        print(f"Training data: {X_train.shape}, Validation data: {X_val.shape}")
        
        # 1. Train LSTM
        print("Training LSTM Model...")
        lstm_model = self.build_lstm_model((X_seq.shape[1], X_seq.shape[2]))
        lstm_history = lstm_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,  # Increased batch size for stability
            verbose=1,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)]
        )
        self.models['LSTM'] = lstm_model
        
        # 2. Train GRU
        print("Training GRU Model...")
        gru_model = self.build_gru_model((X_seq.shape[1], X_seq.shape[2]))
        gru_history = gru_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,
            verbose=1,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)]
        )
        self.models['GRU'] = gru_model
        
        # 3. Train CNN
        print("Training CNN Model...")
        cnn_model = self.build_cnn_model((X_seq.shape[1], X_seq.shape[2]))
        cnn_history = cnn_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,
            verbose=1,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)]
        )
        self.models['CNN'] = cnn_model
        
        # 4. Train XGBoost
        print("Training XGBoost Model...")
        X_flat_final = X_seq_scaled.reshape(X_seq_scaled.shape[0], -1)
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,  # Reduced for faster training
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        xgb_model.fit(X_flat_final, y_seq)
        self.models['XGBoost'] = xgb_model
        
        print("All models trained successfully!")
        return X_seq_scaled, y_seq
    
    def train_simple_models(self, train_data):
        """Train models without sequences"""
        X_train = train_data[self.feature_names]
        y_train = train_data['SOH']
        
        print(f"Simple training data shape: {X_train.shape}")
        
        # Clean the data
        X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        self.scalers['standard'] = RobustScaler()  # Use RobustScaler
        X_scaled = self.scalers['standard'].fit_transform(X_train)
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42)
        xgb_model.fit(X_scaled, y_train)
        self.models['XGBoost'] = xgb_model
        
        # Random Forest
        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)  # Reduced for speed
        rf_model.fit(X_scaled, y_train)
        self.models['RandomForest'] = rf_model
        
        # Simple NN
        simple_nn = Sequential([
            Dense(32, activation='relu', input_shape=(X_scaled.shape[1],)),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        simple_nn.compile(optimizer=Adam(0.001), loss='mse')
        simple_nn.fit(X_scaled, y_train, epochs=30, verbose=1, batch_size=32)
        self.models['Simple_NN'] = simple_nn
        
        return X_scaled, y_train
    
    def predict_remaining_life(self, current_soh, current_cycle):
        """Predict remaining useful life"""
        degradation_rate = 0.15
        remaining_cycles = max(0, (current_soh - self.eol_threshold) / degradation_rate)
        return int(remaining_cycles)
    
    def evaluate_models(self, test_data):
        """Evaluate all models"""
        print("\nEvaluating models...")
        
        results = {}
        
        # Prepare test data
        if 'LSTM' in self.models:
            X_seq_test, y_test = self.prepare_sequences(test_data, self.sequence_length)
            if len(X_seq_test) == 0:
                print("Not enough test data for sequence models!")
                return self.evaluate_simple_models(test_data)
                
            X_flat_test = X_seq_test.reshape(-1, X_seq_test.shape[2])
            X_flat_test_scaled = self.scalers['sequence'].transform(X_flat_test)
            X_seq_test_scaled = X_flat_test_scaled.reshape(X_seq_test.shape)
            X_test_flat = X_seq_test_scaled.reshape(X_seq_test_scaled.shape[0], -1)
        else:
            return self.evaluate_simple_models(test_data)
        
        print(f"Test data size: {len(y_test)}")
        
        for model_name, model in self.models.items():
            try:
                if model_name in ['LSTM', 'GRU', 'CNN']:
                    y_pred = model.predict(X_seq_test_scaled, verbose=0).flatten()
                elif model_name == 'XGBoost':
                    y_pred = model.predict(X_test_flat)
                else:
                    continue  # Skip simple models for sequence data
                
                if len(y_pred) != len(y_test):
                    continue
                
                # Calculate metrics
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                # Predict remaining life
                current_soh = y_test[-1]
                remaining_cycles = self.predict_remaining_life(current_soh, len(test_data))
                
                results[model_name] = {
                    'MAE': mae, 'RMSE': rmse, 'R2': r2,
                    'Predictions': y_pred, 
                    'True': y_test,
                    'Remaining_Cycles': remaining_cycles,
                    'Current_SOH': current_soh
                }
                
                print(f"\n{model_name}:")
                print(f"  MAE: {mae:.3f}% | RMSE: {rmse:.3f}% | R²: {r2:.3f}")
                print(f"  Current SOH: {current_soh:.1f}%")
                print(f"  Remaining Cycles: {remaining_cycles}")
                
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        self.results = results
        return results
    
    def evaluate_simple_models(self, test_data):
        """Evaluate simple models"""
        X_test = test_data[self.feature_names]
        y_test = test_data['SOH']
        
        # Clean test data
        X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_test_scaled = self.scalers['standard'].transform(X_test)
        
        results = {}
        
        for model_name, model in self.models.items():
            try:
                y_pred = model.predict(X_test_scaled)
                
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                current_soh = y_test.iloc[-1]
                remaining_cycles = self.predict_remaining_life(current_soh, len(test_data))
                
                results[model_name] = {
                    'MAE': mae, 'RMSE': rmse, 'R2': r2,
                    'Predictions': y_pred, 
                    'True': y_test.values,
                    'Remaining_Cycles': remaining_cycles,
                    'Current_SOH': current_soh
                }
                
                print(f"\n{model_name}:")
                print(f"  MAE: {mae:.3f}% | RMSE: {rmse:.3f}% | R²: {r2:.3f}")
                print(f"  Current SOH: {current_soh:.1f}%")
                print(f"  Remaining Cycles: {remaining_cycles}")
                
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        self.results = results
        return results
    
    def plot_results(self, all_data, test_data):
        """Plot results with proper error handling"""
        if not self.results:
            print("No results to plot!")
            return
        
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Battery Health Analysis Results', fontsize=16, fontweight='bold')
            
            # Plot 1: All batteries SOH
            ax1 = axes[0, 0]
            batteries = all_data['Battery'].unique()
            colors = plt.cm.tab10(np.linspace(0, 1, len(batteries)))
            
            for i, battery in enumerate(batteries):
                batt_data = all_data[all_data['Battery'] == battery].sort_values('Cycle_Index')
                ax1.plot(batt_data['Cycle_Index'], batt_data['SOH'], 
                        label=battery, color=colors[i], linewidth=2)
            
            ax1.axhline(y=self.eol_threshold, color='r', linestyle='--', 
                       label=f'EOL ({self.eol_threshold}%)')
            ax1.set_xlabel('Cycle Number')
            ax1.set_ylabel('SOH (%)')
            ax1.set_title('All Batteries - SOH Degradation')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Model performance
            ax2 = axes[0, 1]
            model_names = list(self.results.keys())
            maes = [self.results[name]['MAE'] for name in model_names]
            
            bars = ax2.bar(model_names, maes, color=['skyblue', 'lightgreen', 'orange', 'pink'])
            ax2.set_ylabel('MAE (%)')
            ax2.set_title('Model Performance Comparison')
            
            for bar, mae in zip(bars, maes):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{mae:.3f}', ha='center', va='bottom')
            
            # Plot 3: Remaining life
            ax3 = axes[1, 0]
            remaining_cycles = [self.results[name]['Remaining_Cycles'] for name in model_names]
            current_soh = [self.results[name]['Current_SOH'] for name in model_names]
            
            x_pos = np.arange(len(model_names))
            width = 0.35
            
            bars1 = ax3.bar(x_pos - width/2, remaining_cycles, width, 
                           label='Remaining Cycles', alpha=0.7)
            bars2 = ax3.bar(x_pos + width/2, current_soh, width, 
                           label='Current SOH (%)', alpha=0.7)
            
            ax3.set_xlabel('Models')
            ax3.set_ylabel('Values')
            ax3.set_title('Remaining Useful Life Prediction')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(model_names)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Health status
            ax4 = axes[1, 1]
            best_model = min(self.results.items(), key=lambda x: x[1]['MAE'])[0]
            current_soh = self.results[best_model]['Current_SOH']
            
            if current_soh >= 90:
                status, color = "EXCELLENT", 'green'
            elif current_soh >= 80:
                status, color = "GOOD", 'lightgreen'
            elif current_soh >= 70:
                status, color = "FAIR", 'orange'
            else:
                status, color = "POOR", 'red'
            
            ax4.text(0.5, 0.5, f'Health: {status}\nSOH: {current_soh:.1f}%\nEOL: {self.eol_threshold}%', 
                    ha='center', va='center', fontsize=14, 
                    bbox=dict(boxstyle="round", facecolor=color, alpha=0.7))
            ax4.set_title('Battery Health Status')
            ax4.axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Error plotting results: {e}")
    
    def print_summary(self):
        """Print summary of results"""
        if not self.results:
            return
            
        print("\n" + "="*50)
        print("BATTERY HEALTH SUMMARY")
        print("="*50)
        
        best_model = min(self.results.items(), key=lambda x: x[1]['MAE'])[0]
        best = self.results[best_model]
        
        print(f"Best Model: {best_model}")
        print(f"Current SOH: {best['Current_SOH']:.1f}%")
        print(f"Remaining Cycles: {best['Remaining_Cycles']}")
        print(f"Prediction MAE: {best['MAE']:.2f}%")

def main():
    """Main function"""
    try:
        print("🔋 BATTERY HEALTH PREDICTION SYSTEM")
        print("="*50)
        
        predictor = NASA_Battery_Predictor()
        
        print("\n📁 Loading data...")
        raw_data = predictor.load_custom_data()
        
        print("\n🛠️ Creating features...")
        processed_data = predictor.create_features(raw_data)
        
        print(f"\n📊 Final Data Overview:")
        print(f"   Batteries: {list(processed_data['Battery'].unique())}")
        print(f"   Total cycles: {len(processed_data)}")
        
        # Split data
        batteries = processed_data['Battery'].unique()
        if len(batteries) < 2:
            print("Need at least 2 batteries!")
            return
            
        test_battery = batteries[-1]
        train_data = processed_data[processed_data['Battery'] != test_battery]
        test_data = processed_data[processed_data['Battery'] == test_battery]
        
        print(f"\n🔧 Training on: {list(train_data['Battery'].unique())}")
        print(f"🔧 Testing on: {test_battery}")
        
        print(f"\n🤖 Training models...")
        predictor.train_models(train_data)
        
        print(f"\n📈 Evaluating models...")
        results = predictor.evaluate_models(test_data)
        
        if results:
            print(f"\n📊 Generating plots...")
            predictor.plot_results(processed_data, test_data)
            predictor.print_summary()
        else:
            print("No results to display!")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import matplotlib
    matplotlib.use('TkAgg')
    
    main()