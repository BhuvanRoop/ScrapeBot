import axios from "axios";


const api = axios.create({
  baseURL:"https://scrapebot-backend-8jqu.onrender.com"  ,
  // baseURL:"http://localhost:3000/" ,
  withCredentials: true,
});

export default api;
