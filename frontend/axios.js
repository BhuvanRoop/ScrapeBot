import axios from "axios";


const api = axios.create({
  // baseURL:"https://purchase-app-backend.delightfulstone-6bdb3c33.westus2.azurecontainerapps.io/"  ,
  baseURL:"http://localhost:3000/" ,
  withCredentials: true,
});

export default api;
