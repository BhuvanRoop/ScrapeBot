import axios from "axios";


const api = axios.create({
  baseURL:"https://dissolution-backend-fbw1.onrender.com"  ,
  // baseURL:"http://localhost:3000/" ,
  withCredentials: true,
});

export default api;
