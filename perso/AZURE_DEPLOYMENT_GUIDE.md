# Azure Function Deployment Guide

This guide provides step-by-step instructions for deploying your collaborative filtering recommendation system to Azure Functions.

## 📋 Prerequisites

### Required Tools
- [Azure CLI](https://docs.microsoft.com/en-us/cli/azure/install-azure-cli)
- [Azure Functions Core Tools](https://docs.microsoft.com/en-us/azure/azure-functions/functions-run-local#v2)
- [Python 3.8+](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)

### Azure Resources
- Azure subscription
- Resource group
- Storage account
- Function App

## 🚀 Step-by-Step Deployment Process

### Step 1: Prepare Your Environment

1. **Install Azure CLI**:
   ```bash
   # Windows (using winget)
   winget install Microsoft.AzureCLI
   
   # macOS (using Homebrew)
   brew install azure-cli
   
   # Linux
   curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
   ```

2. **Install Azure Functions Core Tools**:
   ```bash
   # Windows (using npm)
   npm install -g azure-functions-core-tools@4 --unsafe-perm true
   
   # macOS (using Homebrew)
   brew tap azure/functions
   brew install azure-functions-core-tools@4
   
   # Linux
   curl https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor > microsoft.gpg
   sudo mv microsoft.gpg /etc/apt/trusted.gpg.d/microsoft.gpg
   sudo sh -c 'echo "deb [arch=amd64] https://packages.microsoft.com/repos/microsoft-ubuntu-$(lsb_release -cs)-prod $(lsb_release -cs) main" > /etc/apt/sources.list.d/dotnetdev.list'
   sudo apt-get update
   sudo apt-get install azure-functions-core-tools-4
   ```

3. **Login to Azure**:
   ```bash
   az login
   ```

### Step 2: Create Azure Resources

1. **Set variables** (replace with your values):
   ```bash
   # Resource group
   RESOURCE_GROUP="collaborative-filtering-rg"
   LOCATION="France Central"
   
   # Storage account
   STORAGE_ACCOUNT="collabfilteringstorage$(date +%s)"
   
   # Function App
   FUNCTION_APP="collab-filtering-func-$(date +%s)"
   
   # App Service Plan
   APP_SERVICE_PLAN="collab-filtering-plan"
   ```

2. **Create resource group**:
   ```bash
   az group create \
     --name $RESOURCE_GROUP \
     --location "$LOCATION"
   ```

3. **Create storage account**:
   ```bash
   az storage account create \
     --name $STORAGE_ACCOUNT \
     --location "$LOCATION" \
     --resource-group $RESOURCE_GROUP \
     --sku Standard_LRS
   ```

4. **Create App Service Plan**:
   ```bash
   az functionapp plan create \
     --resource-group $RESOURCE_GROUP \
     --name $APP_SERVICE_PLAN \
     --location "$LOCATION" \
     --number-of-workers 1 \
     --sku B1 \
     --is-linux
   ```

5. **Create Function App**:
   ```bash
   az functionapp create \
     --resource-group $RESOURCE_GROUP \
     --consumption-plan-location "$LOCATION" \
     --runtime python \
     --runtime-version 3.9 \
     --functions-version 4 \
     --name $FUNCTION_APP \
     --storage-account $STORAGE_ACCOUNT \
     --os-type Linux
   ```

### Step 3: Prepare Your Code

1. **Create deployment package structure**:
   ```bash
   # Create deployment directory
   mkdir azure-deployment
   cd azure-deployment
   
   # Copy Azure Function files
   cp -r ../azure_function/* .
   
   # Copy recommender module
   cp -r ../recommender .
   
   # Create data directory
   mkdir -p data/models
   ```

2. **Update requirements.txt** (ensure all dependencies are included):
   ```bash
   # azure_function/requirements.txt should contain:
   azure-functions
   azure-functions-worker
   numpy>=1.19.0
   pandas>=1.3.0
   scikit-learn>=1.0.0
   scipy>=1.7.0
   joblib>=1.0.0
   ```

3. **Create .funcignore** (to exclude unnecessary files):
   ```bash
   cat > .funcignore << EOF
   .git*
   .vscode
   local.settings.json
   test
   .env
   .python_packages
   __pycache__
   *.pyc
   .DS_Store
   *.md
   EOF
   ```

### Step 4: Upload Model Files

#### Option A: Using Azure Storage Explorer (Recommended)

1. **Download Azure Storage Explorer**: https://azure.microsoft.com/en-us/features/storage-explorer/

2. **Connect to your storage account**:
   - Open Azure Storage Explorer
   - Sign in to your Azure account
   - Navigate to your storage account
   - Create a new container called `data`

3. **Upload model files**:
   ```
   data/
   ├── models/
   │   ├── user_item_matrix.npz
   │   ├── user_similarity_topk.parquet
   │   └── id_mappings.json
   ├── articles_metadata.csv
   └── articles_embeddings.pickle
   ```

#### Option B: Using Azure CLI

1. **Create container**:
   ```bash
   az storage container create \
     --name data \
     --account-name $STORAGE_ACCOUNT
   ```

2. **Upload files**:
   ```bash
   # Upload model files
   az storage blob upload-batch \
     --destination data \
     --source ../data \
     --account-name $STORAGE_ACCOUNT
   ```

#### Option C: Using Azure Portal

1. Go to your storage account in Azure Portal
2. Navigate to "Containers"
3. Create a new container named "data"
4. Upload your model files using the web interface

### Step 5: Configure Application Settings

1. **Set environment variables**:
   ```bash
   # Set storage account connection string
   STORAGE_CONNECTION_STRING=$(az storage account show-connection-string \
     --name $STORAGE_ACCOUNT \
     --resource-group $RESOURCE_GROUP \
     --output tsv)
   
   # Configure Function App settings
   az functionapp config appsettings set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --settings \
     "AzureWebJobsStorage=$STORAGE_CONNECTION_STRING" \
     "FUNCTIONS_WORKER_RUNTIME=python" \
     "FUNCTIONS_EXTENSION_VERSION=~4" \
     "DATA_BASE_DIR=/home/site/wwwroot/data" \
     "MODEL_DIR=/home/site/wwwroot/data/models" \
     "WEBSITE_RUN_FROM_PACKAGE=1"
   ```

2. **Configure CORS** (if needed):
   ```bash
   az functionapp cors add \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --allowed-origins "*"
   ```

### Step 6: Deploy the Function

1. **Deploy using Azure Functions Core Tools**:
   ```bash
   cd azure-deployment
   func azure functionapp publish $FUNCTION_APP --python
   ```

2. **Alternative: Deploy using Azure CLI**:
   ```bash
   # Create deployment package
   zip -r deployment.zip . -x "*.git*" "*.vscode*" "local.settings.json"
   
   # Deploy
   az functionapp deployment source config-zip \
     --resource-group $RESOURCE_GROUP \
     --name $FUNCTION_APP \
     --src deployment.zip
   ```

### Step 7: Upload Data Files to Function App

Since Azure Functions have limited local storage, you need to upload your data files:

#### Option A: Using Kudu (Recommended)

1. **Get Kudu URL**:
   ```bash
   KUDU_URL="https://$FUNCTION_APP.scm.azurewebsites.net"
   echo "Kudu URL: $KUDU_URL"
   ```

2. **Access Kudu**:
   - Go to `https://$FUNCTION_APP.scm.azurewebsites.net`
   - Login with your Azure credentials
   - Navigate to "Debug console" > "CMD"
   - Go to `site/wwwroot`

3. **Create data directory and upload files**:
   ```bash
   # In Kudu console
   mkdir data
   mkdir data\models
   ```

4. **Upload files using Kudu file manager**:
   - Use the file manager in Kudu
   - Upload your model files to `/home/site/wwwroot/data/`

#### Option B: Using Azure CLI with deployment

1. **Create a deployment script**:
   ```bash
   cat > deploy_with_data.sh << 'EOF'
   #!/bin/bash
   
   # Deploy function code
   func azure functionapp publish $FUNCTION_APP --python
   
   # Upload data files using Azure CLI
   az webapp deployment source config-zip \
     --resource-group $RESOURCE_GROUP \
     --name $FUNCTION_APP \
     --src data.zip
   EOF
   
   chmod +x deploy_with_data.sh
   ```

2. **Create data package**:
   ```bash
   zip -r data.zip data/
   ```

3. **Run deployment**:
   ```bash
   ./deploy_with_data.sh
   ```

### Step 8: Test Your Deployment

1. **Get Function App URL**:
   ```bash
   FUNCTION_URL="https://$FUNCTION_APP.azurewebsites.net"
   echo "Function URL: $FUNCTION_URL"
   ```

2. **Test endpoints**:
   ```bash
   # Test individual recommendations
   curl "$FUNCTION_URL/api/recommendations?user_id=0&algo=hybrid&top_n=5"
   
   # Test all recommendations
   curl "$FUNCTION_URL/api/all-recommendations?user_id=0&top_n=5"
   ```

3. **Check logs**:
   ```bash
   az functionapp logs tail \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP
   ```

### Step 9: Configure Authentication (Optional)

1. **Enable authentication**:
   ```bash
   az functionapp auth update \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --enabled true \
     --action LoginWithAzureActiveDirectory
   ```

2. **Configure API keys** (if using function-level auth):
   ```bash
   # Get function keys
   az functionapp function keys list \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --function-name recommendations
   ```

## 🔧 Configuration Options

### Environment Variables

Set these in Azure Portal or using Azure CLI:

```bash
# Required
FUNCTIONS_WORKER_RUNTIME=python
FUNCTIONS_EXTENSION_VERSION=~4
AzureWebJobsStorage=<storage-connection-string>

# Custom
DATA_BASE_DIR=/home/site/wwwroot/data
MODEL_DIR=/home/site/wwwroot/data/models
WEBSITE_RUN_FROM_PACKAGE=1

# Optional
WEBSITE_CONTENTAZUREFILECONNECTIONSTRING=<storage-connection-string>
WEBSITE_CONTENTSHARE=<share-name>
```

### Performance Optimization

1. **Enable Always On** (for Consumption plan):
   ```bash
   az functionapp config set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --always-on true
   ```

2. **Configure memory**:
   ```bash
   az functionapp config set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --memory-size 1536
   ```

3. **Set timeout**:
   ```bash
   az functionapp config set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --function-timeout 300
   ```

## 🚨 Troubleshooting

### Common Issues

1. **"Models not loaded" error**:
   ```bash
   # Check if data files exist
   az webapp ssh --name $FUNCTION_APP --resource-group $RESOURCE_GROUP
   ls -la /home/site/wwwroot/data/
   ```

2. **Import errors**:
   ```bash
   # Check Python packages
   az functionapp logs tail --name $FUNCTION_APP --resource-group $RESOURCE_GROUP
   ```

3. **Memory issues**:
   ```bash
   # Increase memory allocation
   az functionapp config set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --memory-size 3072
   ```

4. **Timeout issues**:
   ```bash
   # Increase timeout
   az functionapp config set \
     --name $FUNCTION_APP \
     --resource-group $RESOURCE_GROUP \
     --function-timeout 600
   ```

### Monitoring

1. **Application Insights**:
   ```bash
   # Enable Application Insights
   az monitor app-insights component create \
     --app $FUNCTION_APP \
     --location "$LOCATION" \
     --resource-group $RESOURCE_GROUP
   ```

2. **View metrics**:
   - Go to Azure Portal
   - Navigate to your Function App
   - Check "Metrics" and "Logs" sections

## 💰 Cost Optimization

### Consumption Plan Tips

1. **Use cold start optimization**:
   - Keep models in memory
   - Use connection pooling
   - Minimize initialization time

2. **Monitor usage**:
   ```bash
   # Check execution count and duration
   az monitor metrics list \
     --resource $FUNCTION_APP \
     --metric "FunctionExecutionCount,FunctionExecutionUnits"
   ```

### Premium Plan Benefits

For production workloads, consider Premium plan:
- No cold starts
- Better performance
- More memory options
- VNet integration

## 🔄 CI/CD Pipeline

### GitHub Actions Example

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to Azure Functions

on:
  push:
    branches: [ main ]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Setup Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r azure_function/requirements.txt
        pip install azure-functions-core-tools
    
    - name: Deploy to Azure Functions
      uses: Azure/functions-action@v1
      with:
        app-name: ${{ secrets.AZURE_FUNCTIONAPP_NAME }}
        package: azure_function
        publish-profile: ${{ secrets.AZURE_FUNCTIONAPP_PUBLISH_PROFILE }}
```

## 📊 Post-Deployment Checklist

- [ ] Function App is running
- [ ] Model files are uploaded
- [ ] Environment variables are set
- [ ] Endpoints are responding
- [ ] Authentication is configured (if needed)
- [ ] Monitoring is enabled
- [ ] Logs are accessible
- [ ] Performance is acceptable
- [ ] Cost monitoring is set up

## 🆘 Support

If you encounter issues:

1. Check Azure Function logs
2. Verify model files are accessible
3. Test locally first
4. Check Azure status page
5. Review Azure documentation

## 📝 Notes

- Model files are large (~100MB+), ensure sufficient storage
- Cold starts may take 10-30 seconds for first request
- Consider using Premium plan for production
- Monitor memory usage and adjust accordingly
- Keep model files updated regularly
