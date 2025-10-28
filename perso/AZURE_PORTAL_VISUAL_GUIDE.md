# Azure Portal Visual Deployment Guide

This guide provides visual step-by-step instructions with detailed descriptions of what you'll see in the Azure Portal interface.

## 🎯 Overview

This guide will walk you through deploying your collaborative filtering system using only the Azure Portal web interface - no command line required!

## 📋 What You'll Create

- **Resource Group**: Container for all your resources
- **Storage Account**: For storing your model files
- **Function App**: Your recommendation API
- **Application Insights**: Monitoring and logging

## 🚀 Step-by-Step Visual Guide

### Step 1: Access Azure Portal

1. **Open your browser** and go to [https://portal.azure.com](https://portal.azure.com)
2. **Sign in** with your Azure account credentials
3. **You'll see the Azure Portal dashboard** with various tiles and services

**What you'll see**: A dashboard with tiles for different Azure services like "Virtual machines", "Storage accounts", "Function apps", etc.

### Step 2: Create Resource Group

1. **Click the hamburger menu** (☰) in the top-left corner
2. **Click "Resource groups"** from the left sidebar
3. **Click the "+ Create" button** (blue button at the top)

**What you'll see**: A form with fields for:
- Subscription (dropdown)
- Resource group name (text field)
- Region (dropdown)

4. **Fill in the form**:
   ```
   Subscription: [Your subscription name]
   Resource group name: collaborative-filtering-rg
   Region: East US
   ```

5. **Click "Review + create"** (blue button at bottom)
6. **Click "Create"** (blue button)

**What you'll see**: A deployment progress screen with a spinning circle and "Deployment in progress" message.

### Step 3: Create Storage Account

1. **Go back to your resource group**:
   - Click "Resource groups" in the left sidebar
   - Click on "collaborative-filtering-rg"

2. **Click "+ Create"** (blue button at the top)
3. **Search for "Storage account"** in the search box
4. **Click on "Storage account"** from the results

**What you'll see**: A form with multiple tabs (Basics, Advanced, Networking, etc.)

5. **Fill in the Basics tab**:
   ```
   Subscription: [Your subscription]
   Resource group: collaborative-filtering-rg
   Storage account name: collabfilteringstorage[add random numbers]
   Region: East US
   Performance: Standard
   Redundancy: Locally-redundant storage (LRS)
   ```

6. **Click "Review + create"**
7. **Click "Create"**

**What you'll see**: Another deployment progress screen.

### Step 4: Create Function App

1. **Go back to your resource group**
2. **Click "+ Create"**
3. **Search for "Function App"**
4. **Click on "Function App"**

**What you'll see**: A form with three tabs: Basics, Hosting, and Monitoring.

5. **Fill in the Basics tab**:
   ```
   Subscription: [Your subscription]
   Resource group: collaborative-filtering-rg
   Function App name: collab-filtering-func-[random]
   Publish: Code
   Runtime stack: Python
   Version: 3.9
   Region: East US
   ```

6. **Go to Hosting tab**:
   ```
   Operating System: Linux
   Plan type: Consumption (Serverless)
   ```

7. **Go to Storage tab**:
   ```
   Storage account: [Select the storage account you created]
   ```

8. **Click "Review + create"**
9. **Click "Create"**

**What you'll see**: A longer deployment progress screen (5-10 minutes).

### Step 5: Configure Function App

1. **Navigate to your Function App**:
   - Go to "Resource groups" → "collaborative-filtering-rg"
   - Click on your Function App name

**What you'll see**: The Function App overview page with various options in the left sidebar.

2. **Configure Application Settings**:
   - Click "Configuration" in the left sidebar
   - Click "+ New application setting"

**What you'll see**: A form with "Name" and "Value" fields.

3. **Add each setting one by one**:
   ```
   Name: FUNCTIONS_WORKER_RUNTIME
   Value: python
   [Click OK]

   Name: FUNCTIONS_EXTENSION_VERSION
   Value: ~4
   [Click OK]

   Name: DATA_BASE_DIR
   Value: /home/site/wwwroot/data
   [Click OK]

   Name: MODEL_DIR
   Value: /home/site/wwwroot/data/models
   [Click OK]

   Name: WEBSITE_RUN_FROM_PACKAGE
   Value: 1
   [Click OK]
   ```

4. **Save all settings**:
   - Click "Save" at the top
   - Click "Continue" when prompted

**What you'll see**: A confirmation message that settings have been saved.

### Step 6: Configure CORS

1. **Click "CORS" in the left sidebar**
2. **Click "+ Add"**
3. **Enter**: `*`
4. **Click "Save"**

**What you'll see**: A list showing your CORS origins.

### Step 7: Deploy Your Code

#### Option A: Using Deployment Center (Recommended)

1. **Click "Deployment Center" in the left sidebar**

**What you'll see**: A page with deployment options and a wizard.

2. **Choose your source**:
   - Click "Local Git" or "External Git"
   - If using GitHub, click "Authorize" and sign in

3. **Configure deployment**:
   ```
   Source: GitHub
   Organization: [Your GitHub username]
   Repository: collaborative-filtering
   Branch: master
   ```

4. **Click "Save"**

**What you'll see**: A deployment progress screen with logs.

#### Option B: Direct Upload

1. **Prepare your code**:
   - Create a ZIP file with your `azure_function/` and `recommender/` folders
   - Make sure all files are included

2. **Upload via Deployment Center**:
   - Click "Deployment Center"
   - Choose "Local Git"
   - Upload your ZIP file

### Step 8: Upload Model Files

#### Using Kudu (Recommended)

1. **Access Kudu**:
   - Go to: `https://[your-function-app-name].scm.azurewebsites.net`
   - Sign in with your Azure credentials

**What you'll see**: A Kudu interface with various options.

2. **Navigate to file manager**:
   - Click "Debug console" → "CMD"

**What you'll see**: A command prompt interface.

3. **Create directories**:
   ```bash
   mkdir data
   mkdir data\models
   ```

4. **Upload files**:
   - Use the file manager in Kudu
   - Navigate to `site/wwwroot`
   - Upload your model files

**What you'll see**: A file browser where you can drag and drop files.

### Step 9: Test Your Deployment

1. **Get your Function URL**:
   - Go back to your Function App in Azure Portal
   - Click "Functions" in the left sidebar
   - Click on your function name
   - Copy the "Function URL"

**What you'll see**: A URL like `https://your-function-app.azurewebsites.net/api/recommendations`

2. **Test in browser**:
   - Open a new tab
   - Go to: `https://[your-function-app].azurewebsites.net/api/recommendations?user_id=0&algo=hybrid&top_n=5`

**What you'll see**: JSON response with recommendations or an error message.

3. **Check logs**:
   - Go back to Azure Portal
   - Click "Log stream" in your Function App

**What you'll see**: Real-time logs showing function executions.

### Step 10: Enable Monitoring

1. **Click "Application Insights" in the left sidebar**
2. **Click "Turn on Application Insights"**
3. **Create new resource or use existing**
4. **Click "Apply"**

**What you'll see**: A confirmation that Application Insights is enabled.

## 🔍 What Each Section Looks Like

### Resource Group Page
- List of all resources in the group
- "+ Create" button at the top
- Resource tiles showing status

### Function App Overview
- Function App name and status
- Left sidebar with options:
  - Overview
  - Functions
  - Deployment Center
  - Configuration
  - CORS
  - Authentication
  - Application Insights
  - Log stream

### Configuration Page
- List of application settings
- "+ New application setting" button
- Name/Value pairs for each setting

### Deployment Center
- Source selection (Git, GitHub, etc.)
- Deployment history
- Logs and status

### Kudu Interface
- File browser
- Command prompt
- Process explorer
- Environment variables

## 🚨 Common Issues and Solutions

### Issue: "Models not loaded" Error
**What you'll see**: Error message in logs or API response
**Solution**: 
1. Check Kudu file manager
2. Verify file paths in Configuration
3. Ensure files are in correct directory

### Issue: Import Errors
**What you'll see**: Python import errors in logs
**Solution**:
1. Check requirements.txt is uploaded
2. Verify all Python files are present
3. Check file structure in Kudu

### Issue: Deployment Fails
**What you'll see**: Red error messages in Deployment Center
**Solution**:
1. Check GitHub repository access
2. Verify branch name
3. Check file structure

### Issue: Function Not Responding
**What you'll see**: Timeout or 500 errors
**Solution**:
1. Check Log stream for errors
2. Verify model files are uploaded
3. Check application settings

## 📊 Monitoring Dashboard

### Application Insights
**What you'll see**:
- Request count charts
- Response time graphs
- Error rate metrics
- User activity data

### Function App Metrics
**What you'll see**:
- Execution count
- Success rate
- Duration
- Memory usage

### Log Stream
**What you'll see**:
- Real-time log entries
- Error messages
- Function execution details
- System messages

## ✅ Success Indicators

### Deployment Success
- ✅ Green checkmarks in deployment logs
- ✅ Function App status shows "Running"
- ✅ No error messages in Log stream

### Function Success
- ✅ API endpoints return JSON responses
- ✅ Recommendations are generated
- ✅ No import or model loading errors

### Monitoring Success
- ✅ Application Insights shows data
- ✅ Metrics are being collected
- ✅ Logs are being written

## 🎉 You're Done!

Once you see:
- ✅ Function App running
- ✅ API endpoints responding
- ✅ Recommendations being generated
- ✅ No errors in logs

Your collaborative filtering system is successfully deployed and ready to use!

## 📞 Need Help?

If you encounter issues:
1. Check the Log stream for error messages
2. Verify all files are uploaded correctly
3. Check application settings
4. Review the troubleshooting section
5. Contact Azure support if needed

---

**Remember**: The Azure Portal interface may look slightly different depending on when you access it, but the core functionality and navigation remain the same.
