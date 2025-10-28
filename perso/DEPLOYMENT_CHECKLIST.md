# Azure Deployment Checklist

Use this checklist to ensure a successful deployment of your collaborative filtering recommendation system.

## 📋 Pre-Deployment Checklist

### Prerequisites
- [ ] Azure CLI installed and configured
- [ ] Azure Functions Core Tools installed
- [ ] Python 3.8+ installed
- [ ] Azure subscription active
- [ ] Model files generated in Google Colab
- [ ] Data files present in `data/` directory

### Data Files Verification
- [ ] `data/models/user_item_matrix.npz` exists
- [ ] `data/models/user_similarity_topk.parquet` exists
- [ ] `data/models/id_mappings.json` exists
- [ ] `data/articles_metadata.csv` exists
- [ ] `data/articles_embeddings.pickle` exists
- [ ] All files are readable and not corrupted

### Code Verification
- [ ] `azure_function/function_app.py` is up to date
- [ ] `azure_function/requirements.txt` has all dependencies
- [ ] `recommender/` module is complete
- [ ] All imports work correctly
- [ ] Local testing passes

## 🚀 Deployment Options

### Option 1: Automated Script (Recommended)
```bash
./deploy_to_azure.sh
```

### Option 2: Manual Deployment
Follow the detailed guide in `AZURE_DEPLOYMENT_GUIDE.md`

### Option 3: Azure Portal
Use the Azure Portal web interface for deployment

## ✅ Post-Deployment Checklist

### Function App Status
- [ ] Function App is running
- [ ] All endpoints are accessible
- [ ] No deployment errors in logs
- [ ] Environment variables are set correctly

### Data Files
- [ ] Model files uploaded successfully
- [ ] Files are accessible from Function App
- [ ] File paths are correct in settings
- [ ] No file permission issues

### API Testing
- [ ] `/api/recommendations` endpoint responds
- [ ] `/api/all-recommendations` endpoint responds
- [ ] Recommendations are generated correctly
- [ ] Response format is as expected
- [ ] Error handling works properly

### Performance
- [ ] Response times are acceptable (< 5 seconds)
- [ ] Memory usage is within limits
- [ ] No timeout errors
- [ ] Cold start performance is acceptable

### Security
- [ ] Authentication configured (if required)
- [ ] CORS settings are appropriate
- [ ] API keys are secure
- [ ] No sensitive data exposed

### Monitoring
- [ ] Application Insights enabled
- [ ] Logs are being collected
- [ ] Metrics are visible
- [ ] Alerts configured (if needed)

## 🔧 Configuration Verification

### Environment Variables
```bash
# Check these are set correctly:
FUNCTIONS_WORKER_RUNTIME=python
FUNCTIONS_EXTENSION_VERSION=~4
DATA_BASE_DIR=/home/site/wwwroot/data
MODEL_DIR=/home/site/wwwroot/data/models
AzureWebJobsStorage=<connection-string>
```

### Function App Settings
- [ ] Runtime: Python 3.9
- [ ] Plan: Consumption or Premium
- [ ] Region: Appropriate for your users
- [ ] Storage: Connected and accessible

## 🧪 Testing Commands

### Basic Health Check
```bash
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=0&algo=hybrid&top_n=1"
```

### Full API Test
```bash
# Test individual recommendations
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=0&algo=content&top_n=3"
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=0&algo=collab&top_n=3"
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=0&algo=hybrid&top_n=3"

# Test all recommendations
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/all-recommendations?user_id=0&top_n=3"
```

### Error Testing
```bash
# Test invalid user_id
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=999999999&algo=hybrid&top_n=3"

# Test invalid algorithm
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations?user_id=0&algo=invalid&top_n=3"

# Test missing parameters
curl "https://YOUR_FUNCTION_APP.azurewebsites.net/api/recommendations"
```

## 📊 Performance Benchmarks

### Expected Response Times
- Content-based: 50-100ms
- Collaborative: 100-200ms
- Hybrid: 150-300ms
- All recommendations: 300-500ms

### Memory Usage
- Cold start: ~200-400MB
- Warm: ~100-200MB
- Peak: < 1GB

### Throughput
- Concurrent requests: 10-50 (depending on plan)
- Requests per minute: 100-1000

## 🚨 Troubleshooting

### Common Issues
- [ ] "Models not loaded" → Check data file paths
- [ ] Import errors → Verify requirements.txt
- [ ] Timeout errors → Increase function timeout
- [ ] Memory errors → Increase memory allocation
- [ ] Cold start issues → Consider Premium plan

### Debug Commands
```bash
# View logs
az functionapp logs tail --name YOUR_FUNCTION_APP --resource-group YOUR_RESOURCE_GROUP

# Check settings
az functionapp config appsettings list --name YOUR_FUNCTION_APP --resource-group YOUR_RESOURCE_GROUP

# Test locally
cd azure_function
func start
```

## 💰 Cost Monitoring

### Consumption Plan
- [ ] Monitor execution count
- [ ] Track execution time
- [ ] Watch memory usage
- [ ] Set up cost alerts

### Premium Plan
- [ ] Monitor instance count
- [ ] Track scaling events
- [ ] Watch for idle instances
- [ ] Optimize for cost

## 🔄 Maintenance

### Regular Tasks
- [ ] Update model files (monthly)
- [ ] Monitor performance metrics
- [ ] Review and optimize costs
- [ ] Update dependencies
- [ ] Backup configuration

### Updates
- [ ] Test updates in staging
- [ ] Deploy during low-traffic periods
- [ ] Monitor after deployment
- [ ] Rollback plan ready

## 📞 Support Resources

- [Azure Functions Documentation](https://docs.microsoft.com/en-us/azure/azure-functions/)
- [Azure CLI Reference](https://docs.microsoft.com/en-us/cli/azure/)
- [Azure Portal](https://portal.azure.com)
- [Function App Logs](https://portal.azure.com → Your Function App → Monitoring → Logs)

## ✅ Final Verification

Before marking deployment as complete:

- [ ] All endpoints return valid JSON
- [ ] Recommendations are relevant and diverse
- [ ] Performance meets requirements
- [ ] Monitoring is working
- [ ] Documentation is updated
- [ ] Team is trained on the system
- [ ] Backup and recovery procedures are in place

---

**Deployment Date**: ___________  
**Deployed By**: ___________  
**Function App URL**: ___________  
**Status**: ___________ ✅
