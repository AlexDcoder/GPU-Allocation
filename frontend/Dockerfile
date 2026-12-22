FROM node:22-alpine AS build
WORKDIR /web
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY 10-show-url.sh /docker-entrypoint.d/10-show-url.sh
RUN chmod +x /docker-entrypoint.d/10-show-url.sh
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 80
