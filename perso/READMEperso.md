# Tuer tous les processus func start
pkill -f "func start"

# Ou tuer spécifiquement les ports 7071 et 7072
lsof -ti:7071 | xargs kill -9
lsof -ti:7072 | xargs kill -9

# Activer l'environnement virtuel et lancer l'API
cd /Users/chaaritoufik/Desktop/dev/AI/OC/PROJET10/collaborative-filtering
source env/bin/activate
cd azure_function
func start --port 7071

# Si le port 7071 est toujours occupé, utiliser un autre port
func start --port 7073

curl "http://localhost:7071/api/recommendations?user_id=1&top_n=5"