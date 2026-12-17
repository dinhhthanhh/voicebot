FROM nginx:1.27-alpine

COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY frontend/index.html frontend/style.css frontend/vad.js frontend/audio.js frontend/app.js frontend/mic-processor.js /usr/share/nginx/html/
COPY frontend/vendor/ /usr/share/nginx/html/vendor/

EXPOSE 80
