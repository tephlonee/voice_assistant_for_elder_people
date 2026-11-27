# Companion frontend: static user app + caregiver dashboard, proxying /api and /ws to the backend.
FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html caregiver.html app.js caregiver.js style.css caregiver.css manifest.json sw.js icon.svg /usr/share/nginx/html/

EXPOSE 80
