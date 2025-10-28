# Azure Portal Deployment Guide

This guide provides step-by-step instructions for deploying your collaborative filtering recommendation system using the Azure Portal web interface.

## 🌐 Prerequisites

### Required Accounts
- **Azure Subscription**: Active Azure subscription
- **GitHub Account**: For code repository access
- **Storage**: ~500MB for model files

### What You'll Need
- Your collaborative filtering code repository
- Model files from Google Colab (`data/` directory)
- Basic understanding of Azure services

## 🚀 Step-by-Step Deployment

### Step 1: Access Azure Portal

1. **Open Azure Portal**:
   - Go to [https://portal.azure.com](https://portal.azure.com)
   - Sign in with your Azure account

2. **Verify Subscription**:
   - Check that you have an active subscription
   - Note your subscription name for later use "Abonnement Azure 1"

### Step 2: Create Resource Group

1. **Navigate to Resource Groups**:
   - Click "Resource groups" in the left sidebar
   - Click "+ Create" button

2. **Configure Resource Group**:
   ```
   Subscription: [Your subscription]
   Resource group name: collaborative-filtering-rg
   Region: East US (or your preferred region)
   ```

3. **Create**:
   - Click "Review + create"
   - Click "Create"
   - Wait for deployment to complete

### Step 3: Create Storage Account

1. **Navigate to Storage Accounts**:
   - In your resource group, click "+ Create"
   - Search for "Storage account"
   - Click "Create"

2. **Configure Storage Account**:
   ```
   Subscription: [Your subscription]
   Resource group: collaborative-filtering-rg
   Storage account name: collabfilteringstorage[random]
   Region: East US (same as resource group)
   Performance: Standard
   Redundancy: Locally-redundant storage (LRS)
   ```

3. **Create**:
   - Click "Review + create"
   - Click "Create"
   - Wait for deployment to complete

### Step 4: Create Function App

1. **Navigate to Function Apps**:
   - In your resource group, click "+ Create"
   - Search for "Function App"
   - Click "Create"

2. **Configure Function App - Basics**:
   ```
   Subscription: [Your subscription]
   Resource group: collaborative-filtering-rg
   Function App name: collab-filtering-func-[random]
   Publish: Code
   Runtime stack: Python
   Version: 3.12
   Region: East US (same as resource group)
   ```

3. **Configure Function App - Hosting**:
   ```
   Operating System: Linux
   Plan: Consumption (Serverless)
   ```
   
   **Note**: If you don't see "Plan" option, look for:
   - "Hosting plan" dropdown
   - "Pricing tier" section
   - "Compute" section
   - Or leave as default (Azure will use Consumption plan)

4. **Configure Function App - Storage**:
   ```
   Storage account: [Select the storage account you created]
   ```

5. **Create**:
   - Click "Review + create"
   - Click "Create"
   - Wait for deployment to complete (5-10 minutes)

### Step 5: Configure Function App Settings

1. **Navigate to Your Function App**:
   - Go to your resource group
   - Click on your Function App name

2. **Configure Application Settings**:
   - In the left sidebar, click "Configuration"
   - Click "+ New application setting"

3. **Add Required Settings**:
   ```
   Name: FUNCTIONS_WORKER_RUNTIME
   Value: python

   Name: FUNCTIONS_EXTENSION_VERSION
   Value: ~4

   Name: DATA_BASE_DIR
   Value: /home/site/wwwroot/data

   Name: MODEL_DIR
   Value: /home/site/wwwroot/data/models

   Name: WEBSITE_RUN_FROM_PACKAGE
   Value: 1
   ```

4. **Save Settings**:
   - Click "Save" after adding each setting
   - Click "Continue" when prompted

### Step 6: Configure CORS

1. **Navigate to CORS**:
   - In your Function App, click "CORS" in the left sidebar

2. **Add Allowed Origins**:
   - Click "+ Add"
   - Enter: `*` (for development) or your specific domain
   - Click "Save"

### Step 7: Deploy Your Code

#### Option A: Direct Upload (Recommended for this project)

1. **Prepare Your Code**:
   - Create a ZIP file containing:
     ```
     azure_function/
     ├── function_app.py
     ├── host.json
     ├── requirements.txt
     └── local.settings.json (optional)
     
     recommender/
     ├── __init__.py
     ├── recommend_content_v2.py
     ├── recommend_collab.py
     ├── recommend_hybrid_v2.py
     └── model_updater.py
     ```

2. **Upload Code**:
   - In your Function App, click "Deployment Center" in the left sidebar
   - Click "Local Git" or "External Git"
   - Follow the deployment wizard

#### Option B: Using Deployment Center

1. **Navigate to Deployment Center**:
   - In your Function App, click "Deployment Center"

2. **Choose Source**:
   - Select "Local Git" or "External Git"
   - If using GitHub, authorize Azure to access your repository

3. **Configure Deployment**:
   ```
   Source: GitHub (or your preferred source)
   Organization: [Your GitHub username]
   Repository: collaborative-filtering
   Branch: master
   ```

4. **Deploy**:
   - Click "Save"
   - Wait for deployment to complete

### Step 8: Upload Model Files

#### Method 1: Using Kudu (Recommended)

1. **Access Kudu**:
   - Go to: `https://collaborative-filtering-rg-v2.scm.azurewebsites.net`
   - Sign in with your Azure credentials

2. **Navigate to File Manager**:
   - Click "Debug console" → "CMD"
   - Navigate to `site/wwwroot`

3. **Create Data Directory**:
   ```bash
   mkdir data
   mkdir data\models
   ```

4. **Upload Files**:
   - Use the file manager in Kudu
   - Upload your model files:
     ```
     data/
     ├── models/
     │   ├── user_item_matrix.npz
     │   ├── user_similarity_topk.parquet
     │   └── id_mappings.json
     ├── articles_metadata.csv
     └── articles_embeddings.pickle
     ```

#### Method 2: Using Azure Storage Explorer

1. **Download Azure Storage Explorer**:
   - Go to [https://azure.microsoft.com/en-us/features/storage-explorer/](https://azure.microsoft.com/en-us/features/storage-explorer/)

2. **Connect to Storage Account**:
   - Open Azure Storage Explorer
   - Sign in to your Azure account
   - Navigate to your storage account

3. **Create Container**:
   - Right-click "Blob Containers"
   - Click "Create blob container"
   - Name it "data"

4. **Upload Files**:
   - Navigate to the "data" container
   - Upload your model files

### Step 9: Test Your Deployment

1. **Get Function URL**:
   - In your Function App, click "Functions" in the left sidebar
   - Click on your function name
   - Copy the "Function URL"

2. **Test Endpoints**:
   ```bash
   # Test individual recommendations
   https://[your-function-app].azurewebsites.net/api/recommendations?user_id=0&algo=hybrid&top_n=5
   
   # Test all recommendations
   https://[your-function-app].azurewebsites.net/api/all-recommendations?user_id=0&top_n=5
   ```

3. **Check Logs**:
   - In your Function App, click "Log stream" in the left sidebar
   - Monitor for any errors or successful executions

### Step 10: Configure Monitoring

1. **Enable Application Insights**:
   - In your Function App, click "Application Insights" in the left sidebar
   - Click "Turn on Application Insights"
   - Create a new Application Insights resource or use existing

2. **Configure Alerts**:
   - Go to "Alerts" in the left sidebar
   - Click "+ Create" → "Alert rule"
   - Configure alerts for errors, high response times, etc.

## 🔧 Advanced Configuration

### Performance Optimization

1. **Navigate to Configuration**:
   - In your Function App, click "Configuration"

2. **Add Performance Settings**:
   ```
   Name: WEBSITE_CONTENTAZUREFILECONNECTIONSTRING
   Value: [Your storage connection string]

   Name: WEBSITE_CONTENTSHARE
   Value: [Your function app name]
   ```

### Memory and Timeout Settings

1. **Navigate to Configuration**:
   - In your Function App, click "Configuration"

2. **Add Performance Settings**:
   ```
   Name: FUNCTIONS_WORKER_PROCESS_COUNT
   Value: 1

   Name: WEBSITE_MAX_DYNAMIC_APPLICATION_SCALE_OUT
   Value: 10
   ```

### Authentication (Optional)

1. **Navigate to Authentication**:
   - In your Function App, click "Authentication" in the left sidebar

2. **Enable Authentication**:
   - Click "Add identity provider"
   - Choose your preferred provider (Microsoft, Google, etc.)
   - Configure as needed

## 🚨 Troubleshooting

### Common Issues

1. **"Models not loaded" Error**:
   - Check that data files are uploaded correctly
   - Verify file paths in application settings
   - Check file permissions in Kudu

2. **Import Errors**:
   - Verify requirements.txt is correct
   - Check that all Python files are uploaded
   - Review deployment logs

3. **Timeout Errors**:
   - Increase function timeout in Configuration
   - Check memory usage
   - Consider upgrading to Premium plan

4. **Cold Start Issues**:
   - Enable "Always On" in Configuration
   - Consider Premium plan for production
   - Optimize model loading

### Debugging Steps

1. **Check Logs**:
   - Go to "Log stream" in your Function App
   - Look for error messages
   - Check "Monitor" section for execution details

2. **Test Locally**:
   - Download your code
   - Test with Azure Functions Core Tools
   - Verify all dependencies work

3. **Check File Structure**:
   - Use Kudu to verify file structure
   - Ensure all files are in correct locations
   - Check file sizes and permissions

## 📊 Monitoring and Maintenance

### Application Insights

1. **View Metrics**:
   - Go to your Application Insights resource
   - Check "Metrics" for performance data
   - Monitor "Failures" and "Performance"

2. **Set Up Alerts**:
   - Create alerts for high error rates
   - Monitor response times
   - Set up notifications

### Cost Management

1. **Monitor Usage**:
   - Go to "Cost Management" in Azure Portal
   - Set up budgets and alerts
   - Review monthly costs

2. **Optimize Costs**:
   - Use Consumption plan for development
   - Consider Premium plan for production
   - Monitor execution count and duration

## 🔄 Updates and Maintenance

### Updating Code

1. **Redeploy**:
   - Update your code locally
   - Use Deployment Center to redeploy
   - Or upload new ZIP file

2. **Update Model Files**:
   - Upload new model files via Kudu
   - Update file paths if needed
   - Test thoroughly

### Backup and Recovery

1. **Backup Configuration**:
   - Export application settings
   - Save deployment configurations
   - Document custom settings

2. **Recovery Plan**:
   - Keep local copies of all files
   - Document deployment process
   - Test recovery procedures

## 📞 Support Resources

- **Azure Portal**: [https://portal.azure.com](https://portal.azure.com)
- **Azure Functions Documentation**: [https://docs.microsoft.com/en-us/azure/azure-functions/](https://docs.microsoft.com/en-us/azure/azure-functions/)
- **Azure Support**: Available through Azure Portal
- **Community Forums**: Azure Community and Stack Overflow

## ✅ Deployment Checklist

- [ ] Resource group created
- [ ] Storage account created
- [ ] Function App created
- [ ] Application settings configured
- [ ] CORS configured
- [ ] Code deployed
- [ ] Model files uploaded
- [ ] Endpoints tested
- [ ] Monitoring enabled
- [ ] Documentation updated

---

**Deployment Date**: ___________  
**Function App URL**: ___________  
**Status**: ___________ ✅
