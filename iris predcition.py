"""
Iris Flower Classification
===========================
A complete machine learning pipeline for classifying iris flowers into species.
Includes data preprocessing, multiple model training, and comprehensive evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

class IrisClassifier:
    """
    A comprehensive iris flower classification system with data preprocessing,
    feature analysis, and multiple model training capabilities.
    """
    
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.feature_names = None
        self.target_names = None
        
    def load_data(self):
        """Load the Iris dataset"""
        print("=" * 80)
        print("STEP 1: LOADING DATA")
        print("=" * 80)
        
        # Load dataset
        iris = load_iris()
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names
        
        # Create DataFrame
        self.data = pd.DataFrame(
            data=iris.data,
            columns=self.feature_names
        )
        self.data['species'] = iris.target
        self.data['species_name'] = [self.target_names[i] for i in iris.target]
        
        print(f"\nDataset loaded successfully!")
        print(f"Shape: {self.data.shape}")
        print(f"\nFeatures: {self.feature_names}")
        print(f"Target Classes: {list(self.target_names)}")
        print(f"\nClass Distribution:")
        print(self.data['species_name'].value_counts())
        
        return self.data
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n" + "=" * 80)
        print("STEP 2: DATA EXPLORATION")
        print("=" * 80)
        
        # Basic statistics
        print("\n--- Statistical Summary ---")
        print(self.data.describe())
        
        # Check for missing values
        print("\n--- Missing Values ---")
        missing = self.data.isnull().sum()
        print(missing[missing > 0] if missing.sum() > 0 else "No missing values found!")
        
        # Check for duplicates
        duplicates = self.data.duplicated().sum()
        print(f"\n--- Duplicates ---")
        print(f"Number of duplicate rows: {duplicates}")
        
        # Class balance
        print("\n--- Class Balance ---")
        class_counts = self.data['species'].value_counts()
        for species_id, count in class_counts.items():
            percentage = (count / len(self.data)) * 100
            print(f"{self.target_names[species_id]}: {count} samples ({percentage:.1f}%)")
        
        # Feature correlations
        print("\n--- Feature Correlations with Target ---")
        X = self.data[self.feature_names]
        y = self.data['species']
        
        correlations = []
        for feature in self.feature_names:
            corr = self.data[feature].corr(y)
            correlations.append((feature, corr))
        
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        for feature, corr in correlations:
            print(f"{feature:30s}: {corr:+.4f}")
        
        return self.data.describe()
    
    def clean_data(self):
        """Clean and preprocess the dataset"""
        print("\n" + "=" * 80)
        print("STEP 3: DATA PREPROCESSING")
        print("=" * 80)
        
        initial_shape = self.data.shape
        
        # Remove duplicates
        self.data = self.data.drop_duplicates()
        print(f"\nRemoved {initial_shape[0] - self.data.shape[0]} duplicate rows")
        
        # Handle missing values (if any)
        if self.data.isnull().sum().sum() > 0:
            self.data = self.data.fillna(self.data.median())
            print("Missing values filled with median")
        else:
            print("No missing values to handle")
        
        print(f"Final dataset shape: {self.data.shape}")
        
        return self.data
    
    def prepare_features(self):
        """Prepare features and target for modeling"""
        print("\n" + "=" * 80)
        print("STEP 4: FEATURE PREPARATION")
        print("=" * 80)
        
        # Separate features and target
        self.X = self.data[self.feature_names].values
        self.y = self.data['species'].values
        
        # Split into train and test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42, stratify=self.y
        )
        
        print(f"\nTraining set size: {self.X_train.shape[0]} samples")
        print(f"Test set size: {self.X_test.shape[0]} samples")
        
        print("\nClass distribution in train set:")
        unique, counts = np.unique(self.y_train, return_counts=True)
        for class_id, count in zip(unique, counts):
            print(f"  {self.target_names[class_id]}: {count} samples")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("\n✓ Features scaled using StandardScaler")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple classification models"""
        print("\n" + "=" * 80)
        print("STEP 5: MODEL TRAINING")
        print("=" * 80)
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM (RBF)': SVC(kernel='rbf', random_state=42),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB()
        }
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"\n--- Training {name} ---")
            
            # Train model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_train_pred = model.predict(self.X_train_scaled)
            y_test_pred = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            train_acc = accuracy_score(self.y_train, y_train_pred)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            precision = precision_score(self.y_test, y_test_pred, average='weighted')
            recall = recall_score(self.y_test, y_test_pred, average='weighted')
            f1 = f1_score(self.y_test, y_test_pred, average='weighted')
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                       cv=5, scoring='accuracy')
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_test_pred)
            
            # Store results
            self.models[name] = model
            self.results[name] = {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_test_pred,
                'confusion_matrix': cm
            }
            
            print(f"  Train Accuracy: {train_acc:.4f}")
            print(f"  Test Accuracy:  {test_acc:.4f}")
            print(f"  Precision:      {precision:.4f}")
            print(f"  Recall:         {recall:.4f}")
            print(f"  F1-Score:       {f1:.4f}")
            print(f"  CV Accuracy:    {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return self.models, self.results
    
    def evaluate_models(self):
        """Comprehensive model evaluation"""
        print("\n" + "=" * 80)
        print("STEP 6: MODEL EVALUATION")
        print("=" * 80)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Test Accuracy': [self.results[m]['test_accuracy'] for m in self.results],
            'Precision': [self.results[m]['precision'] for m in self.results],
            'Recall': [self.results[m]['recall'] for m in self.results],
            'F1-Score': [self.results[m]['f1_score'] for m in self.results],
            'CV Mean': [self.results[m]['cv_mean'] for m in self.results],
            'CV Std': [self.results[m]['cv_std'] for m in self.results]
        }).sort_values('Test Accuracy', ascending=False)
        
        print("\n--- Model Comparison ---")
        print(results_df.to_string(index=False))
        
        # Identify best model
        best_model_name = results_df.iloc[0]['Model']
        best_accuracy = results_df.iloc[0]['Test Accuracy']
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   Test Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
        
        # Detailed classification report for best model
        print(f"\n--- Classification Report: {best_model_name} ---")
        best_predictions = self.results[best_model_name]['predictions']
        print(classification_report(self.y_test, best_predictions, 
                                   target_names=self.target_names))
        
        return results_df
    
    def visualize_results(self):
        """Create comprehensive visualizations"""
        print("\n" + "=" * 80)
        print("STEP 7: VISUALIZATION")
        print("=" * 80)
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Model Accuracy Comparison
        ax1 = plt.subplot(2, 4, 1)
        models_list = list(self.results.keys())
        accuracies = [self.results[m]['test_accuracy'] for m in models_list]
        colors = plt.cm.viridis(np.linspace(0, 1, len(models_list)))
        
        bars = ax1.barh(models_list, accuracies, color=colors)
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Model Comparison - Test Accuracy', fontweight='bold', fontsize=12)
        ax1.set_xlim([0, 1])
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            ax1.text(acc + 0.01, i, f'{acc:.4f}', va='center', fontsize=9)
        
        # 2. Precision-Recall-F1 Comparison (Best 3 Models)
        ax2 = plt.subplot(2, 4, 2)
        top_3_models = models_list[:3]
        metrics = ['Precision', 'Recall', 'F1-Score']
        x = np.arange(len(top_3_models))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [self.results[m][metric.lower().replace('-', '_')] for m in top_3_models]
            ax2.bar(x + i*width, values, width, label=metric)
        
        ax2.set_xlabel('Models')
        ax2.set_ylabel('Score')
        ax2.set_title('Top 3 Models - Metrics Comparison', fontweight='bold', fontsize=12)
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(top_3_models, rotation=15, ha='right')
        ax2.legend()
        ax2.set_ylim([0, 1.1])
        
        # 3. Confusion Matrix (Best Model)
        best_model = max(self.results.items(), key=lambda x: x[1]['test_accuracy'])
        best_name = best_model[0]
        cm = best_model[1]['confusion_matrix']
        
        ax3 = plt.subplot(2, 4, 3)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.target_names,
                   yticklabels=self.target_names,
                   cbar_kws={'label': 'Count'}, ax=ax3)
        ax3.set_xlabel('Predicted')
        ax3.set_ylabel('Actual')
        ax3.set_title(f'Confusion Matrix - {best_name}', fontweight='bold', fontsize=12)
        
        # 4. Feature Distribution by Species (Petal Length)
        ax4 = plt.subplot(2, 4, 4)
        for species_id, species_name in enumerate(self.target_names):
            species_data = self.data[self.data['species'] == species_id]['petal length (cm)']
            ax4.hist(species_data, alpha=0.6, label=species_name, bins=15)
        ax4.set_xlabel('Petal Length (cm)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Petal Length Distribution by Species', fontweight='bold', fontsize=12)
        ax4.legend()
        
        # 5. Feature Distribution by Species (Petal Width)
        ax5 = plt.subplot(2, 4, 5)
        for species_id, species_name in enumerate(self.target_names):
            species_data = self.data[self.data['species'] == species_id]['petal width (cm)']
            ax5.hist(species_data, alpha=0.6, label=species_name, bins=15)
        ax5.set_xlabel('Petal Width (cm)')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Petal Width Distribution by Species', fontweight='bold', fontsize=12)
        ax5.legend()
        
        # 6. Pairwise Feature Relationships
        ax6 = plt.subplot(2, 4, 6)
        for species_id, species_name in enumerate(self.target_names):
            species_data = self.data[self.data['species'] == species_id]
            ax6.scatter(species_data['petal length (cm)'], 
                       species_data['petal width (cm)'],
                       label=species_name, alpha=0.7, s=50)
        ax6.set_xlabel('Petal Length (cm)')
        ax6.set_ylabel('Petal Width (cm)')
        ax6.set_title('Petal Length vs Width', fontweight='bold', fontsize=12)
        ax6.legend()
        
        # 7. Feature Importance (Random Forest)
        if 'Random Forest' in self.models:
            ax7 = plt.subplot(2, 4, 7)
            rf_model = self.models['Random Forest']
            importances = rf_model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            ax7.barh(range(len(importances)), importances[indices], color='teal')
            ax7.set_yticks(range(len(importances)))
            ax7.set_yticklabels([self.feature_names[i] for i in indices])
            ax7.set_xlabel('Importance')
            ax7.set_title('Feature Importance - Random Forest', fontweight='bold', fontsize=12)
        
        # 8. PCA Visualization
        ax8 = plt.subplot(2, 4, 8)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(self.X)
        
        for species_id, species_name in enumerate(self.target_names):
            mask = self.data['species'] == species_id
            ax8.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       label=species_name, alpha=0.7, s=50)
        ax8.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax8.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax8.set_title('PCA - 2D Projection', fontweight='bold', fontsize=12)
        ax8.legend()
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/iris_classification_analysis.png', 
                   dpi=300, bbox_inches='tight')
        print("\n✓ Visualizations saved: iris_classification_analysis.png")
        
        return fig
    
    def predict_sample(self, sample_features, model_name=None):
        """Predict species for a new sample"""
        if model_name is None:
            # Use best model
            model_name = max(self.results.items(), 
                           key=lambda x: x[1]['test_accuracy'])[0]
        
        model = self.models[model_name]
        sample_scaled = self.scaler.transform([sample_features])
        prediction = model.predict(sample_scaled)[0]
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(sample_scaled)[0]
        else:
            probabilities = None
        
        return self.target_names[prediction], probabilities
    
    def run_pipeline(self):
        """Execute the complete ML pipeline"""
        print("\n" + "█" * 80)
        print("IRIS FLOWER CLASSIFICATION - MACHINE LEARNING PIPELINE")
        print("█" * 80)
        
        # Execute all steps
        self.load_data()
        self.explore_data()
        self.clean_data()
        self.prepare_features()
        self.train_models()
        results_df = self.evaluate_models()
        self.visualize_results()
        
        print("\n" + "=" * 80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        
        best_model = results_df.iloc[0]['Model']
        best_accuracy = results_df.iloc[0]['Test Accuracy']
        
        print("\n🎯 Key Takeaways:")
        print(f"  • Dataset: {self.data.shape[0]} samples, {len(self.feature_names)} features")
        print(f"  • Classes: {len(self.target_names)} species (perfectly balanced)")
        print(f"  • Best Model: {best_model}")
        print(f"  • Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
        print(f"  • Test Set Size: {len(self.y_test)} samples")
        
        print("\n📊 Outputs:")
        print("  ✓ Visualizations saved to iris_classification_analysis.png")
        print("  ✓ Models trained and evaluated")
        print("  ✓ Results exported to CSV")
        
        # Example predictions
        print("\n🔮 Example Predictions:")
        example_samples = [
            ([5.1, 3.5, 1.4, 0.2], "Setosa (small flower)"),
            ([6.5, 3.0, 5.2, 2.0], "Virginica (large flower)"),
            ([5.7, 2.8, 4.1, 1.3], "Versicolor (medium flower)")
        ]
        
        for features, description in example_samples:
            prediction, probs = self.predict_sample(features)
            print(f"\n  Sample: {description}")
            print(f"  Features: Sepal L={features[0]}, Sepal W={features[1]}, "
                  f"Petal L={features[2]}, Petal W={features[3]}")
            print(f"  Predicted: {prediction}")
            if probs is not None:
                print(f"  Confidence: ", end="")
                for i, prob in enumerate(probs):
                    print(f"{self.target_names[i]}={prob:.2%} ", end="")
                print()
        
        return self


# Main execution
if __name__ == "__main__":
    # Create and run the classifier
    classifier = IrisClassifier()
    classifier.run_pipeline()
    
    # Save results to CSV
    results_df = pd.DataFrame({
        'Model': list(classifier.results.keys()),
        'Test_Accuracy': [classifier.results[m]['test_accuracy'] for m in classifier.results],
        'Precision': [classifier.results[m]['precision'] for m in classifier.results],
        'Recall': [classifier.results[m]['recall'] for m in classifier.results],
        'F1_Score': [classifier.results[m]['f1_score'] for m in classifier.results],
        'CV_Mean': [classifier.results[m]['cv_mean'] for m in classifier.results],
        'CV_Std': [classifier.results[m]['cv_std'] for m in classifier.results]
    }).sort_values('Test_Accuracy', ascending=False)
    
    results_df.to_csv('/mnt/user-data/outputs/iris_model_results.csv', index=False)
    print("\n📊 Results exported to iris_model_results.csv")