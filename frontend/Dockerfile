FROM nginx:1.27-alpine

COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY frontend/index.html frontend/style.css frontend/audio.js frontend/app.js frontend/mic-processor.js /usr/share/nginx/html/

EXPOSE 80
